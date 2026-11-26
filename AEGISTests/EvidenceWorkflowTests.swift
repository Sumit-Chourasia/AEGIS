//
//  EvidenceWorkflowTests.swift
//  AEGISTests
//
//  Workflow logic with a test double classifier; plus a guard that production code never
//  contains a mock classifier.
//

import CoreGraphics
import Foundation
import SwiftData
import Testing
@testable import AEGIS

@MainActor
struct EvidenceWorkflowTests {
    private func photo() -> CapturedPhoto {
        CapturedPhoto(image: TestFixtures.solidImage(width: 1200, height: 900), source: .photoLibrary)
    }

    @Test func classifyThenSavePersistsFilesEvidenceAndImmutableResult() async throws {
        let config = try TestFixtures.configuration()
        let context = try makeInMemoryContext()
        let asset = try SwiftDataAssetRepository(context: context).createAsset(name: "B", type: .bridge, locationDescription: "", notes: "")
        let repo = SwiftDataInspectionRepository(context: context)
        let inspection = try repo.startInspection(for: asset, title: "T", inspectorName: "I", notes: "")
        let store = EvidenceFileStore(rootURL: temporaryDirectory())
        let workflow = EvidenceWorkflow(photo: photo())
        workflow.normalizedSide = 0.5
        workflow.concreteSurfaceConfirmed = true
        await workflow.classify(with: MockCrackClassifier(configuration: config, crackScore: 0.64))
        #expect(workflow.phase == .classified && workflow.classification?.predictedLabel == .crack)
        #expect(workflow.classifiedRegion == PixelRegion(x: 375, y: 225, side: 450))

        let evidence = try await workflow.save(to: inspection, repository: repo, fileStore: store)
        #expect(workflow.phase == .saved && inspection.evidence.count == 1)
        #expect(evidence.region == PixelRegion(x: 375, y: 225, side: 450) && evidence.originalPixelWidth == 1200)
        #expect(evidence.primaryDetection?.crackScore == 0.64 && evidence.verification == nil)
        #expect(evidence.concreteSurfaceConfirmed)
        let region = try await store.loadImage(named: evidence.regionFileName, inspectionID: inspection.id)
        #expect(region.width == 450 && region.height == 450)
    }

    @Test func movingTheRegionAfterClassificationMakesTheResultStaleAndUnsavable() async throws {
        let config = try TestFixtures.configuration()
        let context = try makeInMemoryContext()
        let asset = try SwiftDataAssetRepository(context: context).createAsset(name: "B", type: .bridge, locationDescription: "", notes: "")
        let repo = SwiftDataInspectionRepository(context: context)
        let inspection = try repo.startInspection(for: asset, title: "T", inspectorName: "I", notes: "")
        let workflow = EvidenceWorkflow(photo: photo())
        workflow.concreteSurfaceConfirmed = true
        await workflow.classify(with: MockCrackClassifier(configuration: config, crackScore: 0.1))
        workflow.normalizedCenter = CGPoint(x: 0.2, y: 0.2)
        #expect(workflow.resultIsStale)
        await #expect(throws: RepositoryError.self) {
            _ = try await workflow.save(to: inspection, repository: repo, fileStore: EvidenceFileStore(rootURL: temporaryDirectory()))
        }
        #expect(inspection.evidence.isEmpty)
    }

    @Test func classifierFailureIsReportedAndNothingIsInvented() async throws {
        let workflow = EvidenceWorkflow(photo: photo())
        workflow.concreteSurfaceConfirmed = true
        await workflow.classify(with: MockCrackClassifier(configuration: try TestFixtures.configuration(), crackScore: nil))
        guard case .failed = workflow.phase else { Issue.record("expected failure, got \(workflow.phase)"); return }
        #expect(workflow.classification == nil)
    }

    @Test func analysisIsRefusedUntilTheInspectorConfirmsAConcreteSurface() async throws {
        let workflow = EvidenceWorkflow(photo: photo())
        #expect(!workflow.concreteSurfaceConfirmed)
        await workflow.classify(with: MockCrackClassifier(configuration: try TestFixtures.configuration(), crackScore: 0.9))
        #expect(workflow.phase == .failed(EvidenceWorkflow.scopeConfirmationRequired))
        #expect(workflow.classification == nil && workflow.classifiedRegion == nil)
    }

    @Test func productionSourcesContainNoMockClassifier() throws {
        let appSources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("AEGIS")
        let enumerator = try #require(FileManager.default.enumerator(at: appSources, includingPropertiesForKeys: nil))
        var swiftFiles = 0
        for case let url as URL in enumerator where url.pathExtension == "swift" {
            swiftFiles += 1
            let text = try String(contentsOf: url, encoding: .utf8)
            #expect(!text.contains("MockCrackClassifier") && !text.contains("FakeClassifier"), "\(url.lastPathComponent)")
        }
        #expect(swiftFiles > 10)
    }
}
