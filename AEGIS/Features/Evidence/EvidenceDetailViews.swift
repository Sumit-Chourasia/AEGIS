//
//  EvidenceDetailViews.swift
//  AEGIS
//

import SwiftData
import SwiftUI

struct EvidenceDetailView: View {
    let evidence: Evidence
    @State private var editingVerification = false

    private var editable: Bool { evidence.inspection?.status == .inProgress }

    var body: some View {
        List {
            Section("Selected region") {
                EvidenceThumbnail(evidence: evidence, fileName: evidence.regionFileName, size: 240)
                    .frame(maxWidth: .infinity)
                LabeledContent("Region", value: "\(evidence.regionSide) × \(evidence.regionSide) px at (\(evidence.regionX), \(evidence.regionY))")
                LabeledContent("Photo", value: "\(evidence.originalPixelWidth) × \(evidence.originalPixelHeight) px · \(evidence.source.displayName)")
                LabeledContent("Captured", value: evidence.capturedAt.formatted(date: .abbreviated, time: .shortened))
            }
            Section("Original photo") {
                EvidenceThumbnail(evidence: evidence, fileName: evidence.originalFileName, size: 240)
                    .frame(maxWidth: .infinity)
            }
            Section("AI result (unchanged model output)") {
                if let detection = evidence.primaryDetection {
                    ClassificationSummary(predictedLabel: detection.predictedLabel, crackScore: detection.crackScore,
                                          threshold: detection.decisionThreshold, modelVersion: detection.modelVersion)
                    ScopeConfirmationNote(confirmed: evidence.concreteSurfaceConfirmed)
                    LabeledContent("Classified", value: detection.createdAt.formatted(date: .abbreviated, time: .standard))
                } else {
                    Text("No AI result recorded.").foregroundStyle(.secondary)
                }
            }
            Section("Inspector verification") {
                if let verification = evidence.verification {
                    LabeledContent("Decision", value: verification.decision.displayName)
                    LabeledContent("Inspector classification", value: verification.confirmedLabel.displayName)
                    HStack {
                        Text("Severity")
                            .alignmentGuide(.listRowSeparatorLeading) { _ in 0 }
                        Spacer()
                        StatusBadge(text: verification.severity.displayName, systemImage: "exclamationmark.triangle",
                                    tint: AEGISColor.severity(verification.severity))
                    }
                    if !verification.notes.isEmpty { LabeledContent("Notes", value: verification.notes) }
                    LabeledContent("Verified by", value: "\(verification.inspectorName), \(verification.verifiedAt.formatted(date: .abbreviated, time: .shortened))")
                } else {
                    Text("Not yet verified.").foregroundStyle(AEGISColor.pending)
                }
                if editable, evidence.primaryDetection != nil {
                    Button(evidence.verification == nil ? "Verify" : "Edit Verification") { editingVerification = true }
                        .accessibilityIdentifier("editVerificationButton")
                }
            }
            Section { AIAssistanceNotice() }
        }
        .navigationTitle("Evidence")
        .sheet(isPresented: $editingVerification) {
            NavigationStack { VerificationEditorView(evidence: evidence, onSaved: { editingVerification = false }) }
        }
    }
}

struct VerificationEditorView: View {
    let evidence: Evidence
    let onSaved: () -> Void
    @Environment(\.modelContext) private var context
    @AppStorage("inspectorName") private var defaultInspector = ""
    @State private var decision: VerificationDecision = .accepted
    @State private var modifiedLabel: CrackLabel = .crack
    @State private var severity: Severity = .notAssessed
    @State private var notes = ""
    @State private var inspectorName = ""
    @State private var errorMessage: String?

    var body: some View {
        Form {
            if let detection = evidence.primaryDetection {
                Section("AI result") {
                    ClassificationSummary(predictedLabel: detection.predictedLabel, crackScore: detection.crackScore,
                                          threshold: detection.decisionThreshold, modelVersion: detection.modelVersion)
                }
            }
            Section("Your decision") {
                Picker("Decision", selection: $decision) {
                    ForEach(VerificationDecision.allCases) { Text($0.displayName).tag($0) }
                }
                .pickerStyle(.inline)
                .labelsHidden()
                .accessibilityIdentifier("verificationDecisionPicker")
                if decision == .modified {
                    Picker("Classification", selection: $modifiedLabel) {
                        ForEach(CrackLabel.allCases) { Text($0.displayName).tag($0) }
                    }
                    if modificationMatchesAI {
                        Text("This is the same as the AI result. Choose Accept instead, or select a different classification.")
                            .font(AEGISFont.caption).foregroundStyle(AEGISColor.pending)
                    }
                }
                Picker("Severity", selection: $severity) {
                    ForEach(Severity.allCases) { Text($0.displayName).tag($0) }
                }
                .disabled(resultingLabel == .noCrack)
                .accessibilityIdentifier("severityPicker")
                if resultingLabel == .noCrack {
                    Text("Severity applies only when you classify the region as a crack.")
                        .font(AEGISFont.caption).foregroundStyle(.secondary)
                        .accessibilityIdentifier("severityNotApplicableNote")
                }
            }
            Section("Notes") {
                TextField("Observations, extent, location on the asset…", text: $notes, axis: .vertical)
                    .lineLimit(3...8)
                    .accessibilityIdentifier("verificationNotesField")
            }
            Section("Inspector") {
                TextField("Inspector name", text: $inspectorName)
                    .textContentType(.name)
            }
            Section {
                Text("Your decision is stored separately from the AI result, which is never changed.")
                    .font(AEGISFont.caption).foregroundStyle(.secondary)
            }
            if let errorMessage { Section { Text(errorMessage).foregroundStyle(.red) } }
        }
        .navigationTitle("Verify Finding")
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(true)
        .toolbar {
            ToolbarItem(placement: .confirmationAction) {
                Button("Save", action: save)
                    .disabled(inspectorName.trimmingCharacters(in: .whitespaces).isEmpty || modificationMatchesAI)
                    .accessibilityIdentifier("saveVerificationButton")
            }
            ToolbarItem(placement: .cancellationAction) { Button("Later", action: onSaved) }
        }
        .onAppear {
            inspectorName = evidence.verification?.inspectorName ?? evidence.inspection?.inspectorName ?? defaultInspector
            if let v = evidence.verification {
                decision = v.decision; modifiedLabel = v.confirmedLabel; severity = v.severity; notes = v.notes
            } else if let ai = evidence.primaryDetection?.predictedLabel {
                // "Modify" means choosing a different classification, so offer the alternative first.
                // This only presets the picker; the decision itself stays the inspector's choice.
                modifiedLabel = ai == .crack ? .noCrack : .crack
            }
            if resultingLabel == .noCrack { severity = .notAssessed }   // e.g. older records with a severity
        }
        .onChange(of: resultingLabel) { _, label in
            if label == .noCrack { severity = .notAssessed }
        }
    }

    /// The inspector classification this form would save.
    private var resultingLabel: CrackLabel? {
        evidence.primaryDetection.map {
            SwiftDataInspectionRepository.confirmedLabel(ai: $0.predictedLabel, decision: decision,
                                                         modifiedLabel: decision == .modified ? modifiedLabel : nil)
        }
    }

    /// "Modify" must change the classification; an identical label is an Accept.
    private var modificationMatchesAI: Bool {
        decision == .modified && modifiedLabel == evidence.primaryDetection?.predictedLabel
    }

    private func save() {
        do {
            try SwiftDataInspectionRepository(context: context)
                .verify(evidence, decision: decision, modifiedLabel: decision == .modified ? modifiedLabel : nil,
                        severity: resultingLabel == .crack ? severity : .notAssessed, notes: notes, inspectorName: inspectorName)
            onSaved()
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

/// Loads an evidence image from the file store, downsampled for display.
struct EvidenceThumbnail: View {
    let evidence: Evidence
    let fileName: String
    let size: CGFloat
    @Environment(AppServices.self) private var services
    @Environment(\.displayScale) private var displayScale
    @State private var image: CGImage?
    @State private var failed = false

    var body: some View {
        Group {
            if let image {
                Image(uiImage: UIImage(cgImage: image)).resizable().scaledToFit()
            } else if failed {
                Image(systemName: "photo.badge.exclamationmark").foregroundStyle(.secondary)
            } else {
                ProgressView()
            }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: AEGISRadius.small))
        .accessibilityLabel("Evidence image")
        .task(id: fileName) {
            guard let inspectionID = evidence.inspection?.id else { failed = true; return }
            do {
                image = try await services.fileStore.loadImage(named: fileName, inspectionID: inspectionID,
                                                               maxPixelSize: Int(size * displayScale))
            } catch {
                failed = true
            }
        }
    }
}
