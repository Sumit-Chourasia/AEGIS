//
//  DataLayerTests.swift
//  AEGISTests
//
//  Repositories, SwiftData relationships, immutable AI output and separate verification.
//

import Foundation
import SwiftData
import Testing
@testable import AEGIS

@MainActor
struct DataLayerTests {
    private func classification(_ score: Double) throws -> CrackClassification {
        CrackClassification.make(crackScore: score, configuration: try TestFixtures.configuration())
    }

    private func setUp() throws -> (ModelContext, SwiftDataAssetRepository, SwiftDataInspectionRepository) {
        let context = try makeInMemoryContext()
        return (context, SwiftDataAssetRepository(context: context), SwiftDataInspectionRepository(context: context))
    }

    private let files = EvidenceFileStore.StoredFiles(originalFileName: "o.jpg", regionFileName: "r.png")

    @Test func assetsAreCreatedValidatedAndUpdated() throws {
        let (_, assets, _) = try setUp()
        #expect(throws: RepositoryError.emptyName) { try assets.createAsset(name: "  ", type: .bridge, locationDescription: "", notes: "") }
        let asset = try assets.createAsset(name: " Pier 7 ", type: .bridge, locationDescription: "North bank", notes: "")
        #expect(asset.name == "Pier 7" && asset.assetType == .bridge)
        try assets.update(asset, name: "Pier 7A", type: .retainingWall, locationDescription: "N", notes: "x")
        #expect(try assets.allAssets().map(\.name) == ["Pier 7A"])
        #expect(asset.assetType == .retainingWall)
    }

    @Test func inspectionEvidenceDetectionAndVerificationAreStoredSeparately() throws {
        let (context, assets, inspections) = try setUp()
        let asset = try assets.createAsset(name: "Culvert 3", type: .culvert, locationDescription: "", notes: "")
        let inspection = try inspections.startInspection(for: asset, title: "Routine", inspectorName: "S. C.", notes: "")
        #expect(inspection.status == .inProgress && asset.inspections.count == 1)

        let evidence = try inspections.addEvidence(to: inspection, id: UUID(), source: .photoLibrary, files: files,
                                                   originalPixelSize: (4032, 3024), region: PixelRegion(x: 10, y: 20, side: 500),
                                                   concreteSurfaceConfirmed: true,
                                                   classification: try classification(0.83))
        let detection = try #require(evidence.primaryDetection)
        #expect(detection.predictedLabel == .crack && detection.crackScore == 0.83 && detection.decisionThreshold == 0.21)
        #expect(detection.modelVersion == "mobilenet_v3_large_v1-fp32" && detection.modelInputWidth == 224)
        #expect(evidence.verification == nil && evidence.region == PixelRegion(x: 10, y: 20, side: 500))
        #expect(evidence.concreteSurfaceConfirmed)

        // Accept: inspector label equals the AI label.
        let v1 = try inspections.verify(evidence, decision: .accepted, modifiedLabel: nil, severity: .medium, notes: "hairline", inspectorName: "S. C.")
        #expect(v1.confirmedLabel == .crack && v1.severity == .medium)
        // Reject: inspector label is the opposite; the SAME verification record is updated.
        let v2 = try inspections.verify(evidence, decision: .rejected, modifiedLabel: nil, severity: .notAssessed, notes: "stain", inspectorName: "S. C.")
        #expect(v2.id == v1.id && v2.confirmedLabel == .noCrack)
        // Modify must change the label: identical to the AI result is refused (that is an Accept).
        #expect(throws: RepositoryError.modificationMustChangeClassification) {
            try inspections.verify(evidence, decision: .modified, modifiedLabel: .crack, severity: .high, notes: "", inspectorName: "S. C.")
        }
        // Severity belongs to cracks: a "no crack" classification cannot carry one.
        #expect(throws: RepositoryError.severityRequiresCrack) {
            try inspections.verify(evidence, decision: .modified, modifiedLabel: .noCrack, severity: .low, notes: "", inspectorName: "S. C.")
        }
        #expect(throws: RepositoryError.severityRequiresCrack) {
            try inspections.verify(evidence, decision: .rejected, modifiedLabel: nil, severity: .critical, notes: "", inspectorName: "S. C.")
        }
        #expect(evidence.verification?.decision == .rejected && evidence.verification?.severity == .notAssessed)   // unchanged by refusals
        let v3 = try inspections.verify(evidence, decision: .modified, modifiedLabel: .noCrack, severity: .notAssessed, notes: "", inspectorName: "S. C.")
        #expect(v3.id == v1.id && v3.confirmedLabel == .noCrack && v3.decision == .modified)
        // The AI output is unchanged by any verification.
        #expect(detection.predictedLabel == .crack && detection.crackScore == 0.83)
        #expect(try context.fetch(FetchDescriptor<DefectDetection>()).count == 1)
        #expect(try context.fetch(FetchDescriptor<Verification>()).count == 1)
    }

    @Test func completedInspectionsAreReadOnly() throws {
        let (_, assets, inspections) = try setUp()
        let asset = try assets.createAsset(name: "Wall", type: .retainingWall, locationDescription: "", notes: "")
        let inspection = try inspections.startInspection(for: asset, title: "T", inspectorName: "I", notes: "")
        let evidence = try inspections.addEvidence(to: inspection, id: UUID(), source: .camera, files: files,
                                                   originalPixelSize: (100, 100), region: PixelRegion(x: 0, y: 0, side: 100),
                                                   concreteSurfaceConfirmed: true, classification: try classification(0.05))
        try inspections.verify(evidence, decision: .accepted, modifiedLabel: nil, severity: .notAssessed, notes: "", inspectorName: "I")
        try inspections.complete(inspection)
        #expect(inspection.status == .completed && inspection.completedAt != nil)
        #expect(throws: RepositoryError.inspectionCompleted) { try inspections.complete(inspection) }
        #expect(throws: RepositoryError.inspectionCompleted) { try inspections.updateNotes(inspection, notes: "x") }
        #expect(throws: RepositoryError.inspectionCompleted) {
            try inspections.verify(evidence, decision: .accepted, modifiedLabel: nil, severity: .low, notes: "", inspectorName: "I")
        }
    }

    @Test func dataPersistsAcrossContextsAndDeletesCascade() throws {
        let container = try PersistenceController.makeContainer(inMemory: true)
        let first = ModelContext(container)
        let asset = try SwiftDataAssetRepository(context: first).createAsset(name: "Bridge", type: .bridge, locationDescription: "", notes: "")
        let repo = SwiftDataInspectionRepository(context: first)
        let inspection = try repo.startInspection(for: asset, title: "T", inspectorName: "I", notes: "n")
        let evidence = try repo.addEvidence(to: inspection, id: UUID(), source: .camera, files: files, originalPixelSize: (10, 10),
                                            region: PixelRegion(x: 0, y: 0, side: 10), concreteSurfaceConfirmed: true, classification: try classification(0.5))
        try repo.verify(evidence, decision: .accepted, modifiedLabel: nil, severity: .low, notes: "ok", inspectorName: "I")

        let second = ModelContext(container)          // a fresh context reads the saved state
        let reloaded = try #require(try second.fetch(FetchDescriptor<Inspection>()).first)
        #expect(reloaded.notes == "n" && reloaded.evidence.count == 1)
        #expect(reloaded.evidence.first?.primaryDetection?.crackScore == 0.5)
        #expect(reloaded.evidence.first?.verification?.notes == "ok")

        second.delete(try #require(try second.fetch(FetchDescriptor<Asset>()).first))
        try second.save()
        for count in [try second.fetchCount(FetchDescriptor<Inspection>()), try second.fetchCount(FetchDescriptor<Evidence>()),
                      try second.fetchCount(FetchDescriptor<DefectDetection>()), try second.fetchCount(FetchDescriptor<Verification>())] {
            #expect(count == 0)
        }
    }

    @Test func verificationRequiresAnAIResult() throws {
        let (context, assets, inspections) = try setUp()
        let asset = try assets.createAsset(name: "A", type: .other, locationDescription: "", notes: "")
        let inspection = try inspections.startInspection(for: asset, title: "T", inspectorName: "I", notes: "")
        let bare = Evidence(source: .camera, originalFileName: "o", regionFileName: "r", originalPixelSize: (1, 1),
                            region: PixelRegion(x: 0, y: 0, side: 1), inspection: inspection)
        context.insert(bare)
        #expect(throws: RepositoryError.verificationRequiresDetection) {
            try inspections.verify(bare, decision: .accepted, modifiedLabel: nil, severity: .low, notes: "", inspectorName: "I")
        }
    }

    @Test func completionIsRefusedWhileObservationsAwaitVerification() throws {
        let (_, assets, inspections) = try setUp()
        let asset = try assets.createAsset(name: "Deck", type: .bridge, locationDescription: "", notes: "")
        let inspection = try inspections.startInspection(for: asset, title: "T", inspectorName: "I", notes: "")
        func add(_ score: Double) throws -> Evidence {
            try inspections.addEvidence(to: inspection, id: UUID(), source: .camera, files: files, originalPixelSize: (100, 100),
                                        region: PixelRegion(x: 0, y: 0, side: 100), concreteSurfaceConfirmed: true,
                                        classification: try classification(score))
        }
        let first = try add(0.9), second = try add(0.05)
        #expect(inspection.evidenceAwaitingVerification.map(\.id) == [first.id, second.id])
        #expect(throws: RepositoryError.evidenceAwaitingVerification(2)) { try inspections.complete(inspection) }
        #expect(inspection.status == .inProgress && inspection.completedAt == nil)

        // Returning to an observation and verifying it reduces what still needs attention.
        try inspections.verify(first, decision: .accepted, modifiedLabel: nil, severity: .high, notes: "", inspectorName: "I")
        #expect(throws: RepositoryError.evidenceAwaitingVerification(1)) { try inspections.complete(inspection) }
        try inspections.verify(second, decision: .accepted, modifiedLabel: nil, severity: .notAssessed, notes: "", inspectorName: "I")
        #expect(inspection.evidenceAwaitingVerification.isEmpty)
        try inspections.complete(inspection)
        #expect(inspection.status == .completed && inspection.completedAt != nil)
    }

    @Test func emptyInspectionsCanBeCompleted() throws {
        let (_, assets, inspections) = try setUp()
        let asset = try assets.createAsset(name: "Wall", type: .retainingWall, locationDescription: "", notes: "")
        let inspection = try inspections.startInspection(for: asset, title: "T", inspectorName: "I", notes: "")
        try inspections.complete(inspection)
        #expect(inspection.status == .completed)
    }

    @Test func observationStatusDistinguishesAwaitingCrackRejectedAndOtherResolved() throws {
        let (context, assets, inspections) = try setUp()
        let asset = try assets.createAsset(name: "Pier", type: .bridge, locationDescription: "", notes: "")
        let inspection = try inspections.startInspection(for: asset, title: "T", inspectorName: "I", notes: "")
        func add(_ score: Double) throws -> Evidence {
            try inspections.addEvidence(to: inspection, id: UUID(), source: .camera, files: files, originalPixelSize: (100, 100),
                                        region: PixelRegion(x: 0, y: 0, side: 100), concreteSurfaceConfirmed: true,
                                        classification: try classification(score))
        }
        let pending = try add(0.9)
        #expect(pending.observationStatus == .awaitingVerification)

        let acceptedCrack = try add(0.9)
        try inspections.verify(acceptedCrack, decision: .accepted, modifiedLabel: nil, severity: .medium, notes: "", inspectorName: "I")
        #expect(acceptedCrack.observationStatus == .verifiedCrack)

        let missedCrack = try add(0.05)            // AI said no crack; inspector says crack
        try inspections.verify(missedCrack, decision: .rejected, modifiedLabel: nil, severity: .low, notes: "", inspectorName: "I")
        #expect(missedCrack.observationStatus == .verifiedCrack)

        let falsePositive = try add(0.9)           // AI said crack; inspector says no crack
        try inspections.verify(falsePositive, decision: .modified, modifiedLabel: .noCrack, severity: .notAssessed, notes: "", inspectorName: "I")
        #expect(falsePositive.observationStatus == .rejectedAI)

        let agreedNoCrack = try add(0.05)
        try inspections.verify(agreedNoCrack, decision: .accepted, modifiedLabel: nil, severity: .notAssessed, notes: "", inspectorName: "I")
        #expect(agreedNoCrack.observationStatus == .otherResolved)

        // Data recorded before completion required verification stays visible as unverified.
        let legacy = try add(0.9)
        inspection.status = .completed
        try context.save()
        #expect(legacy.observationStatus == .closedUnverified && pending.observationStatus == .closedUnverified)
        #expect(inspection.evidenceAwaitingVerification.isEmpty)
    }
}
