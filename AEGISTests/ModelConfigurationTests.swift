//
//  ModelConfigurationTests.swift
//  AEGISTests
//

import Foundation
import Testing
@testable import AEGIS

struct ModelConfigurationTests {
    @Test func bundledConfigurationMatchesTheCommittedSelection() throws {
        let config = try TestFixtures.configuration()
        #expect(config.modelID == "mobilenet_v3_large_v1")
        #expect(config.modelVersion == "mobilenet_v3_large_v1-fp32")
        #expect(config.precision == "fp32")
        #expect(config.decisionThreshold == 0.21)
        #expect(config.classes == ["no_crack", "crack"])
        #expect(config.positiveClass == "crack")
        #expect(config.inputName == "image" && config.inputWidth == 224 && config.inputHeight == 224)
        #expect(config.probabilitiesOutputName == "classLabel_probs")
        #expect(config.coremlPackageSHA256.count == 64 && config.selectionSHA256.count == 64)
        #expect(!config.limitations.isEmpty && config.notIntendedFor.contains("structural safety assessment"))
    }

    @Test func invalidConfigurationsAreRejected() throws {
        let url = try #require(Bundle.main.url(forResource: CrackModelConfiguration.fileName, withExtension: "json"))
        let original = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        let mutations: [(String, Any)] = [("decisionThreshold", 1.5), ("decisionThreshold", 0.0), ("schemaVersion", 99),
                                          ("classes", ["a", "b"]), ("positiveClass", "no_crack"), ("inputWidth", 0)]
        for (key, value) in mutations {
            var copy = original
            copy[key] = value
            let data = try JSONSerialization.data(withJSONObject: copy)
            #expect(throws: (any Error).self, "\(key)=\(value) should be rejected") {
                _ = try CrackModelConfiguration.decode(data)
            }
        }
        #expect(throws: CrackClassifierError.configurationMissing) {
            _ = try CrackModelConfiguration.load(from: TestFixtures.bundle)   // test bundle has no configuration
        }
    }

    @Test func classificationLabelFollowsTheConfiguredThreshold() throws {
        let config = try TestFixtures.configuration()
        #expect(CrackClassification.make(crackScore: 0.21, configuration: config).predictedLabel == .crack)
        #expect(CrackClassification.make(crackScore: 0.2099, configuration: config).predictedLabel == .noCrack)
        let c = CrackClassification.make(crackScore: 0.9, configuration: config)
        #expect(c.decisionThreshold == config.decisionThreshold && c.modelVersion == config.modelVersion)
        #expect(abs(CrackClassification.make(crackScore: 0.1, configuration: config).predictedClassScore - 0.9) < 1e-12)
    }
}
