//
//  CoreMLCrackClassifierTests.swift
//  AEGISTests
//
//  Runs the REAL bundled Core ML model (in the test host app) on synthetic fixtures.
//

import CoreML
import Foundation
import Testing
@testable import AEGIS

struct CoreMLCrackClassifierTests {
    @Test func bundledModelLoadsAndValidatesAgainstItsConfiguration() async throws {
        let config = try TestFixtures.configuration()
        let classifier = try await CoreMLCrackClassifier.load(configuration: config, bundle: .main)
        #expect(classifier.configuration == config)
    }

    @Test func swiftInferenceReproducesPythonCoreMLScoresOnSyntheticFixtures() async throws {
        let config = try TestFixtures.configuration()
        let parity = try TestFixtures.parity()
        #expect(parity.coreml_package_sha256 == config.coremlPackageSHA256)
        let classifier = try await CoreMLCrackClassifier.load(configuration: config, bundle: .main)
        for item in parity.cases {
            let image = try TestFixtures.image(named: item.file)
            #expect(image.width == config.inputWidth && image.height == config.inputHeight)   // no resize involved
            let result = try await classifier.classify(region: image)
            #expect(abs(result.crackScore - item.expected_crack_score) <= 1e-3,
                    "\(item.file): Swift \(result.crackScore) vs Python \(item.expected_crack_score)")
            #expect(result.decisionThreshold == config.decisionThreshold)
            #expect(result.predictedLabel == (result.crackScore >= config.decisionThreshold ? .crack : .noCrack))
            #expect((0...1).contains(result.crackScore))
        }
    }

    @Test func mismatchedConfigurationIsRejectedAtLoad() async throws {
        let config = try TestFixtures.configuration()
        var json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(config)) as! [String: Any]
        json["modelID"] = "some_other_model"
        let wrong = try CrackModelConfiguration.decode(JSONSerialization.data(withJSONObject: json))
        await #expect(throws: CrackClassifierError.self) {
            _ = try await CoreMLCrackClassifier.load(configuration: wrong, bundle: .main)
        }
        json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(config)) as! [String: Any]
        json["resourceName"] = "missing_model"
        let missing = try CrackModelConfiguration.decode(JSONSerialization.data(withJSONObject: json))
        await #expect(throws: CrackClassifierError.modelNotBundled("missing_model")) {
            _ = try await CoreMLCrackClassifier.load(configuration: missing, bundle: .main)
        }
    }

    @Test @MainActor func appServicesReportUnavailableWhenModelIsMissing() async throws {
        let services = AppServices(modelContainer: try PersistenceController.makeContainer(inMemory: true),
                                   fileStore: EvidenceFileStore(rootURL: temporaryDirectory()),
                                   modelBundle: TestFixtures.bundle)            // no model or configuration here
        await services.loadModel()
        guard case .unavailable = services.modelStatus else {
            Issue.record("expected unavailable, got \(services.modelStatus)"); return
        }
        #expect(services.classifier == nil)
    }
}
