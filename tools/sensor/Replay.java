package app.grain.lab;

import android.app.Instrumentation;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.ColorSpace;
import android.os.Bundle;
import android.util.Log;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.DataInputStream;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.util.Arrays;

/** Instrument only our own installed debug APK. No permissions, network or raw data in the app build. */
public final class Replay extends Instrumentation {
    private String dataset;
    private String stocks;
    private boolean sensor;
    private Class<?> core;
    private static final String TAG="GrainReplay";
    private static ByteBuffer allocate(int length){
        return ByteBuffer.allocateDirect(length).order(ByteOrder.LITTLE_ENDIAN);
    }
    private static float[] floats(ByteBuffer src,int n){
        float[] a=new float[n];
        for(int i=0;i<n;i++)a[i]=src.getFloat();
        return a;
    }
    private Method method(String n) throws Exception{
        for(Method m:core.getMethods())if(m.getName().equals(n))return m;
        throw new NoSuchMethodException(n);
    }
    private void save(String token,ByteBuffer data) throws Exception{
        try(FileOutputStream f=new FileOutputStream(new File(getTargetContext().getFilesDir(),"lab-"+dataset+"-"+token))){
            FileChannel c=f.getChannel();data.rewind();while(data.hasRemaining()) c.write(data);
        }
    }
    @Override public void onCreate(Bundle args) {
        super.onCreate(args);
        sensor="sensor".equals(args.getString("mode","sensor"));
        dataset=args.getString("set","small");stocks=args.getString("stocks","0312");
        start();
    }
    @Override public void onStart(){
        Bundle status=new Bundle();
        try{
            boolean prints=dataset.matches("pxl8pro|pxl7pro|p10lite|s7edge|s9");
            if(!dataset.matches("small|native|pxl8pro|pxl7pro|p10lite|s7edge|s9")||!stocks.matches("[0-3]{1,4}"))throw new IllegalArgumentException();
            final Context ctx=getTargetContext();
            ClassLoader cl=ctx.getClassLoader();
            core=cl.loadClass("app.grain.camera.Core");
            int w,h,cfa,sw,sh,rot,i1,i2;float white,ev;
            float[] black,noise,neutral,matrices,gains;ByteBuffer raw;
            try(DataInputStream input=new DataInputStream(getContext().getAssets().open(dataset+".graw"))){
                byte[] first=new byte[8*4+53*4];input.readFully(first);
                ByteBuffer meta=ByteBuffer.wrap(first).order(ByteOrder.LITTLE_ENDIAN);
                w=meta.getInt();h=meta.getInt();cfa=meta.getInt();sw=meta.getInt();sh=meta.getInt();
                rot=meta.getInt();i1=meta.getInt();i2=meta.getInt();
                if(w<2||h<2||w>8500||h>6200||sw>100||sh>100||sw<1||sh<1)throw new IllegalArgumentException();
                white=meta.getFloat();ev=meta.getFloat();
                black=floats(meta,4);noise=floats(meta,8);neutral=floats(meta,3);matrices=floats(meta,36);
                byte[] gain=new byte[sw*sh*16];input.readFully(gain);
                gains=floats(ByteBuffer.wrap(gain).order(ByteOrder.LITTLE_ENDIAN),sw*sh*4);
                raw=allocate(2*w*h); byte[] temp=new byte[65536];
                for(int count;(count=input.read(temp))>0;)raw.put(temp,0,count);
                if(raw.hasRemaining())throw new IllegalArgumentException();raw.rewind();
            }
            Log.i(TAG,dataset+" "+w+"x"+h+" rot="+rot+" cfa="+cfa+" EV="+ev+" neutral="+Arrays.toString(neutral));
            ByteBuffer output=allocate(w*h*4),mosaic=allocate(w*h*2);
            for(int k=0;k<stocks.length();k++){
                int stock=stocks.charAt(k)-'0';
                float[] wb=new float[4],ccm=new float[9];
                boolean ok=(Boolean)method("filmColor").invoke(null,stock==1,i1,i2,matrices,wb,ccm);
                if(!ok)throw new AssertionError("Color matrices");
                float[] look={0,0,0,1,1,stock,ev,1,neutral[0],neutral[1],neutral[2],0,sensor?1:0};
                float[] nir=null;
                if(stock==2){
                    ByteBuffer guide=allocate(384*288*3);
                    look[7]=(Float)method("preview").invoke(null,raw,w,w,h,cfa,black,white,wb,ccm,384,288,guide,1,gains,sw,sh);
                    save("preview",guide);
                    Class<?> net=cl.loadClass("app.grain.camera.NirNet");
                    Object instance=net.getConstructor(Context.class).newInstance(ctx);
                    try{
                        Object pair=net.getMethod("run",ByteBuffer.class).invoke(instance,guide);
                        nir=(float[])pair.getClass().getMethod("getFirst").invoke(pair);
                        if(nir.length!=384*288)throw new AssertionError();
                        ByteBuffer dump=allocate(nir.length*4);dump.asFloatBuffer().put(nir);save("nir",dump);
                        Log.i(TAG,dataset+" IR "+net.getMethod("getBackend").invoke(instance)+" previewGain="+look[7]);
                    }finally{net.getMethod("close").invoke(instance);}
                }
                raw.rewind();output.clear();mosaic.clear();
                long start=System.nanoTime();
                method("process").invoke(null,new ByteBuffer[]{raw},new int[]{w},w,h,cfa,black,white,noise,wb,ccm,gains,sw,sh,look,rot,42,1,
                    output,mosaic,new ByteBuffer[0],new int[0],new float[0],nir,nir==null?0:384,nir==null?0:288);
                long elapsed=(System.nanoTime()-start)/1000000L;
                if(prints) {
                    int ow=rot%180==0?w:h,oh=rot%180==0?h:w;
                    Bitmap bmp=Bitmap.createBitmap(ow,oh,Bitmap.Config.ARGB_8888,false,ColorSpace.get(ColorSpace.Named.DISPLAY_P3));
                    output.rewind();bmp.copyPixelsFromBuffer(output);
                    File file=new File(ctx.getFilesDir(),"lab-"+dataset+"-"+stock+".jpg");
                    try(FileOutputStream f=new FileOutputStream(file)){
                        if(!bmp.compress(Bitmap.CompressFormat.JPEG,97,f))throw new AssertionError();
                    }finally{bmp.recycle();}
                }else{
                    save(stock+".rgba",output);
                    if(k==0)save("bayer",mosaic);
                }
                Log.i(TAG,dataset+" stock="+stock+" ms="+elapsed+" sensor="+sensor+" calibrated="+ok+" wb="+Arrays.toString(wb));
            }
            status.putString("stream","PASS "+dataset+" "+stocks+"\n");finish(-1,status);
        }catch(Throwable e){
            Log.e(TAG,"Replay failed",e);
            status.putString("stream","FAIL "+Log.getStackTraceString(e));finish(0,status);
        }
    }
}
