//
//  CrackModelConfiguration.swift
//  AEGIS
//
//  Decodes Resources/MLModels/AEGISModelConfiguration.json, generated from the committed model
//  selection by ml/export/install_app_model.py. This file is the only source of the decision
//  threshold, labels, input/output names and provenance used by the app.
//

import Foundation

nonisolated struct CrackModelConfiguration: Codable, Equatable, Sendable {
    struct ValidationSummary: Codable, Equatable, Sendable {
        let n: Int
        let precision: Double
        let recall: Double
        let f2: Double
    }

    let schemaVersion: Int
    let modelID: String
    let modelVersion: String
    let architecture: String
    let precision: String
    let resourceName: String
    let coremlPackageSHA256: String
    let checkpointSHA256: String
    let selectionSHA256: String
    let decisionThreshold: Double
    let thresholdPolicy: String
    let classes: [String]
    let positiveClass: String
    let inputName: String
    let inputWidth: Int
    let inputHeight: Int
    let labelOutputName: String
    let probabilitiesOutputName: String
    let preprocessing: String
    let intendedUse: String
    let notIntendedFor: [String]
    let scoreInterpretation: String
    let validationSummary: ValidationSummary
    let limitations: [String]

    static let fileName = "AEGISModelConfiguration"
    static let supportedSchemaVersion = 1

    static func load(from bundle: Bundle) throws -> CrackModelConfiguration {
        guard let url = bundle.url(forResource: fileName, withExtension: "json") else {
            throw CrackClassifierError.configurationMissing
        }
        return try decode(Data(contentsOf: url))
    }

    static func decode(_ data: Data) throws -> CrackModelConfiguration {
        let config = try JSONDecoder().decode(CrackModelConfiguration.self, from: data)
        try config.validate()
        return config
    }

    func validate() throws {
        guard schemaVersion == Self.supportedSchemaVersion else {
            throw CrackClassifierError.configurationInvalid("unsupported schema version \(schemaVersion)")
        }
        guard decisionThreshold > 0, decisionThreshold < 1 else {
            throw CrackClassifierError.configurationInvalid("decision threshold \(decisionThreshold) outside (0, 1)")
        }
        guard Set(classes) == Set(CrackLabel.allCases.map(\.rawValue)), positiveClass == CrackLabel.crack.rawValue else {
            throw CrackClassifierError.configurationInvalid("unexpected classes \(classes)")
        }
        guard inputWidth > 0, inputHeight > 0 else {
            throw CrackClassifierError.configurationInvalid("invalid input size")
        }
    }
}
