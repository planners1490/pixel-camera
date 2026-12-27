// measure tone files... | measure lamps files...   (TSV to stdout; files processed in parallel)
import Foundation
import CoreGraphics
import ImageIO

func load(_ p: String, maxDim: Int) -> (Int, Int, [UInt8])? {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: p) as CFURL, nil),
          let im = CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: maxDim, kCGImageSourceCreateThumbnailWithTransform: true] as CFDictionary) else { return nil }
    let w = im.width, h = im.height
    var px = [UInt8](repeating: 0, count: w * h * 4)
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.draw(im, in: CGRect(x: 0, y: 0, width: w, height: h))
    return (w, h, px)
}
let edges: [Float] = [0, 0.04, 0.08, 0.15, 0.25, 0.4, 0.6, 0.8, 1.01]

func tone(_ f: String) -> String? {
    guard let (w, h, px) = load(f, maxDim: 800) else { return nil }
    let x0 = Int(Double(w) * 0.12), y0 = Int(Double(h) * 0.12)
    var ys = [Float](), cs = [[Float]](repeating: [], count: 3)
    var band = [[Double]](repeating: [0, 0, 0, 0, 0], count: 8)
    for y in y0..<(h - y0) { for x in x0..<(w - x0) {
        let i = (y * w + x) * 4
        let r = Float(px[i]) / 255, g = Float(px[i+1]) / 255, b = Float(px[i+2]) / 255
        let Y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        ys.append(Y); cs[0].append(r); cs[1].append(g); cs[2].append(b)
        let k = edges.lastIndex { Y >= $0 }!
        let mx = max(r, g, b), mn = min(r, g, b)
        band[min(k, 7)][0] += 1; band[min(k, 7)][1] += Double(r); band[min(k, 7)][2] += Double(g); band[min(k, 7)][3] += Double(b)
        band[min(k, 7)][4] += Double(mx > 0.02 ? (mx - mn) / mx : 0)
    } }
    ys.sort(); for c in 0..<3 { cs[c].sort() }
    let n = ys.count
    var o = [(f as NSString).lastPathComponent]
    for p in [1, 5, 25, 50, 75, 95, 99] { o.append(String(format: "%.3f", ys[n * p / 100])) }
    for c in 0..<3 { o.append(String(format: "%.3f", cs[c][n / 100])) }          // black point per channel
    for c in 0..<3 { o.append(String(format: "%.3f", cs[c][n * 99 / 100])) }     // white point per channel
    for k in 0..<8 {
        let m = max(band[k][0], 1)
        o.append(String(format: "%.4f %.3f %.3f %.3f %.3f", band[k][0] / Double(n), band[k][1] / m, band[k][2] / m, band[k][3] / m, band[k][4] / m))
    }
    return o.joined(separator: " ")
}

// Light sources: compact white cores on a dark surround; radial R,G,B profile -> halo width and colour.
func lamps(_ f: String) -> String? {
    guard let (w, h, px) = load(f, maxDim: 2048) else { return nil }
    let pxmm = Double(max(w, h)) / 36
    var lab = [Int32](repeating: 0, count: w * h)
    func core(_ i: Int) -> Bool { let j = i * 4; return px[j] >= 238 && px[j+1] >= 225 && px[j+2] >= 200 }
    var out = [String](), next: Int32 = 0
    var stack = [Int]()
    for s in 0..<(w * h) where lab[s] == 0 && core(s) {
        next += 1; lab[s] = next; stack = [s]
        var area = 0, sx = 0.0, sy = 0.0, minx = w, maxx = 0, miny = h, maxy = 0
        while let p = stack.popLast() {
            let x = p % w, y = p / w
            area += 1; sx += Double(x); sy += Double(y); minx = min(minx, x); maxx = max(maxx, x); miny = min(miny, y); maxy = max(maxy, y)
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let xx = x + dx, yy = y + dy
                if xx < 0 || yy < 0 || xx >= w || yy >= h { continue }
                let q = yy * w + xx
                if lab[q] == 0 && core(q) { lab[q] = next; stack.append(q) }
            }
        }
        let bw = maxx - minx + 1, bh = maxy - miny + 1
        let rc = (Double(area) / Double.pi).squareRoot()
        if area < 9 || rc > 0.9 * pxmm || Double(max(bw, bh)) > 1.8 * Double(min(bw, bh)) || Double(area) < 0.55 * Double(bw * bh) { continue }
        let cx = sx / Double(area), cy = sy / Double(area)
        let rmax = Int(rc + 1.6 * pxmm)
        if Int(cx) - rmax < 0 || Int(cy) - rmax < 0 || Int(cx) + rmax >= w || Int(cy) + rmax >= h { continue }
        // median per ring is robust to neighbours (other lamps, poles)
        var rings = [[[UInt8]]](repeating: [[], [], []], count: rmax + 1)
        for y in (Int(cy) - rmax)...(Int(cy) + rmax) { for x in (Int(cx) - rmax)...(Int(cx) + rmax) {
            let r = Int(((Double(x) - cx) * (Double(x) - cx) + (Double(y) - cy) * (Double(y) - cy)).squareRoot())
            if r > rmax { continue }
            let j = (y * w + x) * 4
            rings[r][0].append(px[j]); rings[r][1].append(px[j+1]); rings[r][2].append(px[j+2])
        } }
        func med(_ r: Int, _ c: Int) -> Double { let a = rings[r][c].sorted(); return a.isEmpty ? 0 : Double(a[a.count / 2]) }
        let bg = (0..<3).map { c in (rmax - Int(0.2 * pxmm)...rmax).map { med($0, c) }.reduce(0, +) / Double(Int(0.2 * pxmm) + 1) }
        if 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2] > 70 { continue }
        let r0 = Int(rc.rounded(.up)) + 2
        let pk = med(r0, 0) - bg[0]
        if pk < 30 { continue }
        var r50 = rmax
        for r in r0...rmax where med(r, 0) - bg[0] < 0.5 * pk { r50 = r; break }
        if r50 == rmax { continue }
        let rm = (r0 + r50) / 2
        // profile of red and green excess at fixed mm offsets from the core edge
        var prof = [String]()
        for mm in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3] {
            let r = min(rmax, Int(rc + mm * pxmm))
            prof.append(String(format: "%.0f/%.0f/%.0f", med(r, 0), med(r, 1), med(r, 2)))
        }
        out.append(String(format: "%@ %.1f %.3f %.3f %.0f %.0f %.0f %.0f %.0f %.0f %.0f ", (f as NSString).lastPathComponent, pxmm, rc / pxmm, (Double(r50) - rc) / pxmm,
                          pk + bg[0], med(rm, 0), med(rm, 1), med(rm, 2), bg[0], bg[1], bg[2]) + prof.joined(separator: " ") + String(format: " %.0f %.0f", cx, cy))
    }
    return out.isEmpty ? nil : out.joined(separator: "\n")
}

// Red spill next to bright (not clipped) surfaces: redness R-(G+B)/2 of dark pixels 0.1-0.35 mm from a solid
// bright area vs dark pixels 0.9-1.6 mm away; everything within 1.6 mm of a clipped source is left out.
func spill(_ f: String) -> String? {
    guard let (w, h, px) = load(f, maxDim: 1024) else { return nil }
    let pxmm = Double(max(w, h)) / 36, N = w * h
    func boxsum(_ m: [Float], _ r: Int) -> [Float] {
        var t = [Float](repeating: 0, count: N), o = [Float](repeating: 0, count: N)
        for y in 0..<h { var acc: Float = 0
            for x in 0...min(r, w - 1) { acc += m[y * w + x] }
            for x in 0..<w { t[y * w + x] = acc; if x + r + 1 < w { acc += m[y * w + x + r + 1] }; if x - r >= 0 { acc -= m[y * w + x - r] } } }
        for x in 0..<w { var acc: Float = 0
            for y in 0...min(r, h - 1) { acc += t[y * w + x] }
            for y in 0..<h { o[y * w + x] = acc; if y + r + 1 < h { acc += t[(y + r + 1) * w + x] }; if y - r >= 0 { acc -= t[(y - r) * w + x] } } }
        return o
    }
    var Y = [Float](repeating: 0, count: N), rho = [Float](repeating: 0, count: N), clip = Y, bright = Y
    for i in 0..<N {
        let r = Float(px[i*4]) / 255, g = Float(px[i*4+1]) / 255, b = Float(px[i*4+2]) / 255
        Y[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b; rho[i] = r - 0.5 * (g + b)
        clip[i] = Y[i] > 0.94 ? 1 : 0
        bright[i] = (Y[i] > 0.55 && Y[i] <= 0.94 && r - g < 0.15) ? 1 : 0
    }
    let r015 = max(1, Int(0.15 * pxmm)), side = Float((2 * r015 + 1) * (2 * r015 + 1))
    let bs = boxsum(bright, r015)
    var solid = [Float](repeating: 0, count: N)
    for i in 0..<N { solid[i] = (bright[i] > 0 && bs[i] > 0.8 * side) ? 1 : 0 }
    let lamp = boxsum(clip, Int(1.6 * pxmm))
    let d10 = boxsum(solid, max(1, Int(0.10 * pxmm))), d35 = boxsum(solid, Int(0.35 * pxmm)), d90 = boxsum(solid, Int(0.9 * pxmm)), d160 = boxsum(solid, Int(1.6 * pxmm))
    var near = [Float](), far = [Float](), yn = Float(0), yf = Float(0)
    let x0 = Int(Double(w) * 0.1), y0 = Int(Double(h) * 0.1)
    for y in y0..<(h - y0) { for x in x0..<(w - x0) {
        let i = y * w + x
        if Y[i] > 0.22 || lamp[i] > 0 { continue }
        if d35[i] > 0 && d10[i] == 0 { near.append(rho[i]); yn += Y[i] }
        else if d160[i] > 0 && d90[i] == 0 { far.append(rho[i]); yf += Y[i] }
    } }
    if near.count < 300 || far.count < 300 { return nil }
    near.sort(); far.sort()
    return String(format: "%@ %d %d %.4f %.4f %.3f %.3f", (f as NSString).lastPathComponent, near.count, far.count, near[near.count / 2], far[far.count / 2], yn / Float(near.count), yf / Float(far.count))
}

let a = CommandLine.arguments
let files = Array(a[2...])
var res = [String?](repeating: nil, count: files.count)
let lock = NSLock()
DispatchQueue.concurrentPerform(iterations: files.count) { i in
    let r = a[1] == "tone" ? tone(files[i]) : a[1] == "spill" ? spill(files[i]) : lamps(files[i])
    lock.lock(); res[i] = r; lock.unlock()
}
for r in res { if let r = r { print(r) } }
