//
//  EvidenceStorageTests.swift
//  AEGISTests
//
//  Files and records stay consistent: a failed database save removes the files it just wrote,
//  never touches files referenced by another record, and reports files it could not remove.
//

import CoreGraphics
import Foundation
import SwiftData
import Testing
@testable import AEGIS

/// Delegates to the real repository; `addEvidence` fails and the reference check can be scripted.
final class FailingSaveRepository: InspectionRepository {
    struct SaveFailed: LocalizedError { var errorDescription: String? { "simulated database failure" } }
    struct CheckFailed: Error {}
    let base: SwiftDataInspectionRepository
    /// Simulates a saved record that already uses the file names.
    var referencesEveryFile = false
    var referenceCheckFails = false

    init(base: SwiftDataInspectionRepository) { self.base = base }

    func startInspection(for asset: Asset, title: String, inspectorName: String, notes: String) throws -> Inspection {
        try base.startInspection(for: asset, title: title, inspectorName: inspectorName, notes: notes)
    }
    func updateNotes(_ inspection: Inspection, notes: String) throws { try base.updateNotes(inspection, notes: notes) }
    func complete(_ inspection: Inspection) throws { try base.complete(inspection) }
    func addEvidence(to inspection: Inspection, id: UUID, source: EvidenceSource, files: EvidenceFileStore.StoredFiles,
                     originalPixelSize: (width: Int, height: Int), region: PixelRegion, concreteSurfaceConfirmed: Bool,
                     classification: CrackClassification) throws -> Evidence {
        throw SaveFailed()
    }
    func verify(_ evidence: Evidence, decision: VerificationDecision, modifiedLabel: CrackLabel?, severity: Severity,
                notes: String, inspectorName: String) throws -> Verification {
        try base.verify(evidence, decision: decision, modifiedLabel: modifiedLabel, severity: severity, notes: notes,
                        inspectorName: inspectorName)
    }
    func allInspections() throws -> [Inspection] { try base.allInspections() }
    func isEvidenceFileReferenced(_ fileName: String) throws -> Bool {
        if referenceCheckFails { throw CheckFailed() }
        return try referencesEveryFile || base.isEvidenceFileReferenced(fileName)
    }
}

/// A file manager whose deletions fail, to exercise cleanup failures.
final class UndeletableFileManager: FileManager, @unchecked Sendable {
    struct DeleteFailed: LocalizedError { var errorDescription: String? { "simulated deletion failure" } }
    override func removeItem(at URL: URL) throws { throw DeleteFailed() }
}

@MainActor
struct EvidenceStorageTests {
    private struct Setup {
        let context: ModelContext
        let repo: SwiftDataInspectionRepository
        let inspection: Inspection
        let root: URL
    }

    private func setUp() throws -> Setup {
        let context = try makeInMemoryContext()
        let asset = try SwiftDataAssetRepository(context: context).createAsset(name: "B", type: .bridge, locationDescription: "", notes: "")
        let repo = SwiftDataInspectionRepository(context: context)
        let inspection = try repo.startInspection(for: asset, title: "T", inspectorName: "I", notes: "")
        return Setup(context: context, repo: repo, inspection: inspection, root: temporaryDirectory())
    }

    private func classifiedWorkflow() async throws -> EvidenceWorkflow {
        let workflow = EvidenceWorkflow(photo: CapturedPhoto(image: TestFixtures.solidImage(width: 400, height: 300), source: .photoLibrary))
        workflow.concreteSurfaceConfirmed = true
        await workflow.classify(with: MockCrackClassifier(configuration: try TestFixtures.configuration(), crackScore: 0.7))
        #expect(workflow.phase == .classified)
        return workflow
    }

    /// Every file in the inspection folder, including hidden temporary files.
    private func files(in root: URL, _ inspection: Inspection) -> Set<String> {
        let folder = root.appendingPathComponent(inspection.id.uuidString)
        return Set((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [])
    }

    @Test func successfulSaveKeepsBothFilesAndTheRecordReferencesThem() async throws {
        let s = try setUp()
        let evidence = try await classifiedWorkflow().save(to: s.inspection, repository: s.repo, fileStore: EvidenceFileStore(rootURL: s.root))
        #expect(files(in: s.root, s.inspection) == [evidence.originalFileName, evidence.regionFileName])
        #expect(try s.repo.isEvidenceFileReferenced(evidence.originalFileName))
        #expect(try s.repo.isEvidenceFileReferenced(evidence.regionFileName))
        #expect(try !s.repo.isEvidenceFileReferenced("unrelated.png"))
    }

    @Test func failedDatabaseSaveRemovesOnlyTheNewFiles() async throws {
        let s = try setUp()
        let store = EvidenceFileStore(rootURL: s.root)
        let kept = try await classifiedWorkflow().save(to: s.inspection, repository: s.repo, fileStore: store)
        let before = files(in: s.root, s.inspection)

        let workflow = try await classifiedWorkflow()
        await #expect(throws: FailingSaveRepository.SaveFailed.self) {
            _ = try await workflow.save(to: s.inspection, repository: FailingSaveRepository(base: s.repo), fileStore: store)
        }
        guard case .failed = workflow.phase else { Issue.record("expected failed phase, got \(workflow.phase)"); return }
        // The new files are gone, no temporary files remain, the earlier record's files are untouched.
        #expect(files(in: s.root, s.inspection) == before)
        #expect(s.inspection.evidence.map(\.id) == [kept.id])
        _ = try await store.loadImage(named: kept.regionFileName, inspectionID: s.inspection.id)
    }

    @Test func filesAreKeptAndReportedWhenCleanupFails() async throws {
        let s = try setUp()
        let store = EvidenceFileStore(rootURL: s.root, fileManager: UndeletableFileManager())
        let workflow = try await classifiedWorkflow()
        do {
            _ = try await workflow.save(to: s.inspection, repository: FailingSaveRepository(base: s.repo), fileStore: store)
            Issue.record("save should fail")
        } catch let EvidenceSaveError.filesKept(reason, names, why) {
            #expect(reason == "simulated database failure")
            #expect(why.contains("simulated deletion failure"))
            #expect(Set(names) == files(in: s.root, s.inspection))     // reported names are exactly what is left
            #expect(names.count == 2)
        }
        #expect(s.inspection.evidence.isEmpty)
    }

    @Test func filesAreKeptWhenReferencedOrWhenTheReferenceCheckFails() async throws {
        for checkFails in [false, true] {
            let s = try setUp()
            let failing = FailingSaveRepository(base: s.repo)
            failing.referencesEveryFile = !checkFails
            failing.referenceCheckFails = checkFails
            let workflow = try await classifiedWorkflow()
            do {
                _ = try await workflow.save(to: s.inspection, repository: failing, fileStore: EvidenceFileStore(rootURL: s.root))
                Issue.record("save should fail")
            } catch let EvidenceSaveError.filesKept(_, names, why) {
                #expect(why.contains(checkFails ? "could not be checked" : "references them"))
                #expect(Set(names) == files(in: s.root, s.inspection))
                #expect(names.count == 2)
            }
        }
    }

    @Test func storeNeverOverwritesAnExistingEvidenceFile() async throws {
        let s = try setUp()
        let store = EvidenceFileStore(rootURL: s.root)
        let image = TestFixtures.solidImage(width: 20, height: 20)
        let id = UUID()
        let first = try await store.store(original: image, region: image, evidenceID: id, inspectionID: s.inspection.id)
        let url = await store.fileURL(named: first.regionFileName, inspectionID: s.inspection.id)
        let original = try Data(contentsOf: url)
        await #expect(throws: EvidenceFileStoreError.fileAlreadyExists(first.originalFileName)) {
            _ = try await store.store(original: TestFixtures.solidImage(width: 20, height: 20, gray: 0.1),
                                      region: image, evidenceID: id, inspectionID: s.inspection.id)
        }
        #expect(try Data(contentsOf: url) == original)
        #expect(files(in: s.root, s.inspection) == [first.originalFileName, first.regionFileName])   // no temp files
    }
}
