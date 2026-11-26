//
//  CrackClassification.swift
//  AEGIS
//
//  The classifier abstraction. Production uses CoreMLCrackClassifier; test doubles live only
//  in the test target. The protocol takes one region, so automatic tiling can later be built
//  on top of it (classifying several regions) without changing callers of a single region.
//

import CoreGraphics
import Foundation

/// The result of classifying one image region. Produced by the model, never edited.
nonisolated struct CrackClassification: Equatable, Sendable {
    /// Softmax output for the `crack` class. Not a calibrated probability.
    let crackScore: Double
    let decisionThreshold: Double
    let predictedLabel: CrackLabel
    let modelID: String
    let modelVersion: String
    let inputWidth: Int
    let inputHeight: Int
    let createdAt: Date

    /// Confidence of the predicted class (crack score or 1 − crack score), as displayed.
    var predictedClassScore: Double { predictedLabel == .crack ? crackScore : 1 - crackScore }

    static func make(crackScore: Double, configuration: CrackModelConfiguration, now: Date = .now) -> CrackClassification {
        CrackClassification(crackScore: crackScore, decisionThreshold: configuration.decisionThreshold,
                            predictedLabel: crackScore >= configuration.decisionThreshold ? .crack : .noCrack,
                            modelID: configuration.modelID, modelVersion: configuration.modelVersion,
                            inputWidth: configuration.inputWidth, inputHeight: configuration.inputHeight, createdAt: now)
    }
}

nonisolated protocol CrackClassifier: Sendable {
    var configuration: CrackModelConfiguration { get }
    /// Classifies one upright image region. The region is resized to the model input size.
    func classify(region: CGImage) async throws -> CrackClassification
}

nonisolated enum CrackClassifierError: LocalizedError, Equatable {
    case configurationMissing
    case configurationInvalid(String)
    case modelNotBundled(String)
    case modelMismatch(String)
    case preprocessingFailed
    case outputMissing(String)

    var errorDescription: String? {
        switch self {
        case .configurationMissing: "The model configuration file is missing from the app."
        case .configurationInvalid(let why): "The model configuration is invalid: \(why)."
        case .modelNotBundled(let name):
            "The Core ML model \(name) is not included in this build, so no classification can be produced. "
                + "Developers: install it with ml/export/install_app_model.py and rebuild (see README.md)."
        case .modelMismatch(let why): "The bundled model does not match its configuration: \(why)."
        case .preprocessingFailed: "The selected region could not be prepared for the model."
        case .outputMissing(let name): "The model did not return the expected output \(name)."
        }
    }
}
