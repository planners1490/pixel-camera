// nirfit <dataset root> : learns log2(NIR / visible luminance) as a function of chromaticity (and luminance)
// from registered RGB + NIR pairs (EPFL RGB-NIR Scene Dataset). Prints the table and a held-out error.
import Foundation
import CoreGraphics
import ImageIO

func load(_ p: String, _ maxDim: Int) -> (Int, Int, [UInt8])? {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: p) as CFURL, nil),
          let im = CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: maxDim] as CFDictionary) else { return nil }
    let w = im.width, h = im.height
    var px = [UInt8](repeating: 0, count: w * h * 4)
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.draw(im, in: CGRect(x: 0, y: 0, width: w, height: h))
    return (w, h, px)
}
var lin = [Float](repeating: 0, count: 256)
for i in 0..<256 { let v = Float(i) / 255; lin[i] = v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4) }
let NA = 20, NB = 20, NL = 3, NH = 48 // chroma bins, luminance bins, histogram bins over [-4, 4] stops
let a0: Float = -0.3, a1: Float = 0.5, b0: Float = -0.4, b1: Float = 0.5
func cell(_ r: Float, _ g: Float, _ b: Float) -> (Int, Int, Int)? {
    let s = r + g + b
    if s < 0.02 { return nil }
    let ca = (r - g) / s, cb = (b - 0.5 * (r + g)) / s
    let ia = Int((ca - a0) / (a1 - a0) * Float(NA)), ib = Int((cb - b0) / (b1 - b0) * Float(NB))
    if ia < 0 || ia >= NA || ib < 0 || ib >= NB { return nil }
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (ia, ib, y < 0.06 ? 0 : y < 0.25 ? 1 : 2)
}
var hist = [Int32](repeating: 0, count: NA * NB * NL * NH)
var pairs = [(String, String)]()
let fm = FileManager.default
if let en = fm.enumerator(atPath: CommandLine.arguments[1]) {
    for case let f as String in en where f.hasSuffix("_rgb.tiff") {
        let n = CommandLine.arguments[1] + "/" + f.replacingOccurrences(of: "_rgb.tiff", with: "_nir.tiff")
        if fm.fileExists(atPath: n) { pairs.append((CommandLine.arguments[1] + "/" + f, n)) }
    }
}
pairs.sort { $0.0 < $1.0 }
FileHandle.standardError.write("pairs \(pairs.count)\n".data(using: .utf8)!)
struct Sample { var r: Float, g: Float, b: Float, d: Float }
var held = [Sample]()
for (k, pr) in pairs.enumerated() {
    guard let (w, h, c) = load(pr.0, 384), let (w2, h2, n) = load(pr.1, 384), w == w2, h == h2 else { continue }
    var samples = [Sample](), neutral = [Float]()
    for i in 0..<(w * h) {
        if c[i*4] > 247 || c[i*4+1] > 247 || c[i*4+2] > 247 || n[i*4] > 247 { continue }
        let r = lin[Int(c[i*4])], g = lin[Int(c[i*4+1])], b = lin[Int(c[i*4+2])], ni = lin[Int(n[i*4])]
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        if y < 0.01 || ni < 0.005 { continue }
        let d = log2(ni / y)
        samples.append(Sample(r: r, g: g, b: b, d: d))
        let mx = max(r, g, b), mn = min(r, g, b)
        if (mx - mn) / mx < 0.12 && y > 0.05 && y < 0.7 { neutral.append(d) }
    }
    if neutral.count < 300 { continue }   // no grey reference to tie the two exposures together
    neutral.sort()
    let off = neutral[neutral.count / 2]
    for s in samples {
        let d = s.d - off
        if k % 5 == 4 { if held.count < 4_000_000 { held.append(Sample(r: s.r, g: s.g, b: s.b, d: d)) }; continue }
        guard let (ia, ib, il) = cell(s.r, s.g, s.b) else { continue }
        let ih = min(NH - 1, max(0, Int((d + 4) / 8 * Float(NH))))
        hist[((il * NB + ib) * NA + ia) * NH + ih] += 1
    }
}
// medians; cells with few samples fall back to the luminance-pooled cell, then to 0 (handled by the caller: nan)
var table = [Float](repeating: .nan, count: NA * NB * NL)
func median(_ hs: [Int32]) -> (Float, Int) {
    let tot = hs.reduce(0) { $0 + Int($1) }
    if tot == 0 { return (.nan, 0) }
    var acc = 0
    for (i, v) in hs.enumerated() { acc += Int(v); if acc * 2 >= tot { return ((Float(i) + 0.5) / Float(NH) * 8 - 4, tot) } }
    return (.nan, tot)
}
for ib in 0..<NB { for ia in 0..<NA {
    var pooled = [Int32](repeating: 0, count: NH)
    for il in 0..<NL { for ih in 0..<NH { pooled[ih] += hist[((il * NB + ib) * NA + ia) * NH + ih] } }
    let (pm, pn) = median(pooled)
    for il in 0..<NL {
        let (m, n) = median(Array(hist[(((il * NB + ib) * NA + ia) * NH)..<(((il * NB + ib) * NA + ia + 1) * NH)]))
        table[(il * NB + ib) * NA + ia] = n >= 400 ? m : (pn >= 400 ? pm : .nan)
    }
} }
// held-out error
var e0 = 0.0, e1 = 0.0, cnt = 0.0
for s in held { guard let (ia, ib, il) = cell(s.r, s.g, s.b) else { continue }; let t = table[(il * NB + ib) * NA + ia]; if t.isNaN { continue }
    e0 += Double(s.d * s.d); e1 += Double((s.d - t) * (s.d - t)); cnt += 1 }
FileHandle.standardError.write(String(format: "held-out rms (stops): NIR=luminance %.3f, table %.3f over %.0f px\n", (e0 / cnt).squareRoot(), (e1 / cnt).squareRoot(), cnt).data(using: .utf8)!)
print(NA, NB, NL, a0, a1, b0, b1)
for il in 0..<NL { for ib in 0..<NB { print((0..<NA).map { let v = table[(il * NB + ib) * NA + $0]; return v.isNaN ? "nan" : String(format: "%.2f", v) }.joined(separator: " ")) } }
