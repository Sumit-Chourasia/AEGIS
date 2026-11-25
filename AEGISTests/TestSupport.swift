//
//  TestSupport.swift
//  AEGISTests
//
//  Test doubles and helpers. These exist only in the test target; production code always
//  uses CoreMLCrackClassifier.
//

import CoreGraphics
import Foundation
import SwiftData
import Testing
import UIKit
@testable import AEGIS

final class FixtureBundleToken {}

enum TestFixtures {
    static var bundle: Bundle { Bundle(for: FixtureBundleToken.self) }

    static func image(named name: String) throws -> CGImage {
        let url = try #require(bundle.url(forResource: (name as NSString).deletingPathExtension, withExtension: "png"))
        let data = try Data(contentsOf: url)
        return try #require(UIImage(data: data)?.cgImage)
    }

    struct ParityCase: Decodable { let file: String; let synthetic_crack_line: Bool; let expected_crack_score: Double }
    struct Parity: Decodable { let coreml_package_sha256: String; let cases: [ParityCase] }

    static func parity() throws -> Parity {
        let url = try #require(bundle.url(forResource: "parity_expected", withExtension: "json"))
        return try JSONDecoder().decode(Parity.self, from: Data(contentsOf: url))
    }

    /// A solid RGB image of the given pixel size.
    static func solidImage(width: Int, height: Int, gray: CGFloat = 0.6) -> CGImage {
        let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        context.setFillColor(gray: gray, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return context.makeImage()!
    }

    static func configuration() throws -> CrackModelConfiguration {
        try CrackModelConfiguration.load(from: .main)   // the host app bundle
    }
}

/// Deterministic classifier for workflow tests. Never used by the app.
struct MockCrackClassifier: CrackClassifier {
    let configuration: CrackModelConfiguration
    let crackScore: Double?

    func classify(region: CGImage) async throws -> CrackClassification {
        guard let crackScore else { throw CrackClassifierError.outputMissing("mock failure") }
        return CrackClassification.make(crackScore: crackScore, configuration: configuration)
    }
}

@MainActor
func makeInMemoryContext() throws -> ModelContext {
    ModelContext(try PersistenceController.makeContainer(inMemory: true))
}

func temporaryDirectory() -> URL {
    FileManager.default.temporaryDirectory.appendingPathComponent("AEGISTests-\(UUID().uuidString)", isDirectory: true)
}
