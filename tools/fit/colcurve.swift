// colcurve img x0 x1 y0 y1 step colour(r|g|b|k) -> per column: mean y of pixels of that colour
import Foundation
import CoreGraphics
import ImageIO
let a = CommandLine.arguments
let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: a[1]) as CFURL, nil)!
let im = CGImageSourceCreateImageAtIndex(src, 0, nil)!
let w = im.width, h = im.height
var px = [UInt8](repeating: 0, count: w * h * 4)
let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
ctx.draw(im, in: CGRect(x: 0, y: 0, width: w, height: h))
let x0 = Int(a[2])!, x1 = Int(a[3])!, y0 = Int(a[4])!, y1 = Int(a[5])!, step = Int(a[6])!, col = a[7]
for x in stride(from: x0, through: x1, by: step) {
    var s = 0.0, n = 0.0
    for y in y0...y1 {
        let i = (y * w + x) * 4
        let r = Int(px[i]), g = Int(px[i+1]), b = Int(px[i+2])
        let hit = col == "r" ? (r > 180 && g < 110 && b < 110) : col == "g" ? (g > 170 && r < 120 && b < 120) : col == "b" ? (b > 180 && r < 110 && g < 110) : (r + g + b < 200)
        if hit { s += Double(y); n += 1 }
    }
    if n > 0 { print(x, String(format: "%.1f", s / n)) }
}
