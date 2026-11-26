//
//  EvidenceCaptureFlow.swift
//  AEGIS
//
//  Select region → classify on-device → save evidence and AI result → verify.
//

import SwiftData
import SwiftUI

struct EvidenceCaptureFlow: View {
    let inspection: Inspection
    @Environment(\.dismiss) private var dismiss
    @State private var workflow: EvidenceWorkflow
    @State private var showingAnalysis = false

    init(inspection: Inspection, photo: CapturedPhoto) {
        self.inspection = inspection
        _workflow = State(initialValue: EvidenceWorkflow(photo: photo))
    }

    var body: some View {
        RegionSelectionView(workflow: workflow)
            .navigationTitle("Select Region")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Classify") { showingAnalysis = true }
                        .disabled(!workflow.concreteSurfaceConfirmed)
                        .accessibilityIdentifier("classifyRegionButton")
                }
            }
            .navigationDestination(isPresented: $showingAnalysis) {
                AnalysisView(workflow: workflow, inspection: inspection, onFinished: { dismiss() })
            }
    }
}

/// Lets the inspector place and size a square region of interest on the photo.
struct RegionSelectionView: View {
    @Bindable var workflow: EvidenceWorkflow
    @State private var dragStart: CGPoint?

    private var uiImage: UIImage { UIImage(cgImage: workflow.photo.preview) }

    var body: some View {
        VStack(spacing: AEGISSpacing.m) {
            GeometryReader { geo in
                let fitted = fittedRect(container: geo.size)
                let region = workflow.region
                let scale = fitted.width / CGFloat(workflow.photo.image.width)
                let box = CGRect(x: fitted.minX + CGFloat(region.x) * scale, y: fitted.minY + CGFloat(region.y) * scale,
                                 width: CGFloat(region.side) * scale, height: CGFloat(region.side) * scale)
                ZStack(alignment: .topLeading) {
                    Image(uiImage: uiImage)
                        .resizable()
                        .frame(width: fitted.width, height: fitted.height)
                        .position(x: fitted.midX, y: fitted.midY)
                        .accessibilityLabel("Captured photo")
                    Rectangle()
                        .strokeBorder(Color.yellow, lineWidth: 3)
                        .background(Color.yellow.opacity(0.08))
                        .frame(width: box.width, height: box.height)
                        .position(x: box.midX, y: box.midY)
                        .accessibilityLabel("Selected region")
                        .accessibilityHint("Drag to move the region.")
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture()
                        .onChanged { value in
                            let start = dragStart ?? workflow.normalizedCenter
                            dragStart = start
                            workflow.normalizedCenter = CGPoint(
                                x: min(1, max(0, start.x + value.translation.width / fitted.width)),
                                y: min(1, max(0, start.y + value.translation.height / fitted.height)))
                        }
                        .onEnded { _ in dragStart = nil }
                )
            }
            .frame(minHeight: 280)

            VStack(alignment: .leading, spacing: AEGISSpacing.s) {
                HStack(alignment: .top, spacing: AEGISSpacing.m) {
                    if let crop = workflow.displayRegionImage() {
                        Image(uiImage: UIImage(cgImage: crop))
                            .resizable()
                            .interpolation(.high)
                            .frame(width: 96, height: 96)
                            .clipShape(RoundedRectangle(cornerRadius: AEGISRadius.small))
                            .accessibilityLabel("Region preview")
                    }
                    VStack(alignment: .leading, spacing: AEGISSpacing.xs) {
                        Text("Region preview").font(AEGISFont.sectionTitle)
                        Text("\(workflow.region.side) × \(workflow.region.side) px from a \(workflow.photo.image.width) × \(workflow.photo.image.height) photo")
                            .font(AEGISFont.metadata.monospacedDigit())
                            .foregroundStyle(.secondary)
                        Text("Frame a close-up of the concrete surface. The region is resized to the model's 224 × 224 input.")
                            .font(AEGISFont.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                Slider(value: $workflow.normalizedSide, in: EvidenceWorkflow.minimumSide...1) {
                    Text("Region size")
                } minimumValueLabel: {
                    Image(systemName: "minus.magnifyingglass")
                } maximumValueLabel: {
                    Image(systemName: "plus.magnifyingglass")
                }
                .accessibilityIdentifier("regionSizeSlider")
                InputScopeConfirmation(isConfirmed: $workflow.concreteSurfaceConfirmed)
            }
            .padding(.horizontal)
            AIAssistanceNotice(compact: true).padding(.horizontal)
        }
        .padding(.vertical)
    }

    private func fittedRect(container: CGSize) -> CGRect {
        let w = CGFloat(workflow.photo.image.width), h = CGFloat(workflow.photo.image.height)
        let scale = min(container.width / w, container.height / h)
        let size = CGSize(width: w * scale, height: h * scale)
        return CGRect(x: (container.width - size.width) / 2, y: (container.height - size.height) / 2,
                      width: size.width, height: size.height)
    }
}

/// Asks the inspector to confirm the region is within the model's training scope before
/// analysis. The app cannot recognise unsupported images itself, so this is a workflow
/// safeguard, not a check of the image.
struct InputScopeConfirmation: View {
    @Binding var isConfirmed: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: AEGISSpacing.xs) {
            Toggle(isOn: $isConfirmed) {
                Text("The region is a close-up of a concrete surface").font(AEGISFont.metadata.weight(.semibold))
            }
            .accessibilityIdentifier("concreteSurfaceToggle")
            Text("The model was trained only on close-up photos of concrete surfaces. It cannot tell when a photo is outside that scope and will still return a score, so results for other subjects (vegetation, other materials, distant or general views) are not reliable and must not be used.")
                .font(AEGISFont.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Runs the real on-device classifier on the selected region and saves the evidence.
struct AnalysisView: View {
    let workflow: EvidenceWorkflow
    let inspection: Inspection
    let onFinished: () -> Void
    @Environment(AppServices.self) private var services
    @Environment(\.modelContext) private var context
    @State private var savedEvidence: Evidence?
    @State private var saveError: String?

    var body: some View {
        List {
            Section {
                if let crop = workflow.displayRegionImage(for: workflow.classifiedRegion ?? workflow.region) {
                    Image(uiImage: UIImage(cgImage: crop))
                        .resizable()
                        .scaledToFit()
                        .frame(maxHeight: 260)
                        .frame(maxWidth: .infinity)
                        .accessibilityLabel("Selected region")
                }
            }
            Section("AI result") {
                switch services.modelStatus {
                case .loading:
                    ProgressView("Loading on-device model…")
                case .unavailable(let reason):
                    ContentUnavailableView("Model unavailable", systemImage: "cpu.fill",
                                           description: Text("No classification can be produced. \(reason)"))
                case .available:
                    resultContent
                }
            }
            Section { AIAssistanceNotice() }
            if let saveError { Section { Text(saveError).foregroundStyle(.red) } }
        }
        .navigationTitle("Classification")
        .navigationBarTitleDisplayMode(.inline)
        .task(id: services.modelStatus) {
            if services.modelStatus == .available, workflow.classification == nil || workflow.resultIsStale,
               let classifier = services.classifier {
                await workflow.classify(with: classifier)
            }
        }
        .navigationDestination(item: $savedEvidence) { evidence in
            VerificationEditorView(evidence: evidence, onSaved: onFinished)
        }
    }

    @ViewBuilder
    private var resultContent: some View {
        switch workflow.phase {
        case .selecting, .classifying:
            ProgressView("Classifying on device…")
        case .failed(let message):
            Label(message, systemImage: "xmark.octagon").foregroundStyle(.red)
        case .classified, .saving, .saved:
            if let result = workflow.classification {
                ClassificationSummary(predictedLabel: result.predictedLabel, crackScore: result.crackScore,
                                      threshold: result.decisionThreshold, modelVersion: result.modelVersion)
                ScopeConfirmationNote(confirmed: workflow.concreteSurfaceConfirmed)
                Button {
                    Task { await save() }
                } label: {
                    Label("Save Evidence and Verify", systemImage: "square.and.arrow.down")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(workflow.phase == .saving || savedEvidence != nil)
                .accessibilityIdentifier("saveEvidenceButton")
            }
        }
    }

    private func save() async {
        do {
            savedEvidence = try await workflow.save(to: inspection, repository: SwiftDataInspectionRepository(context: context),
                                                    fileStore: services.fileStore)
        } catch {
            saveError = error.localizedDescription
        }
    }
}

/// States what the inspector confirmed about the input, without implying the app checked it.
struct ScopeConfirmationNote: View {
    let confirmed: Bool

    var body: some View {
        Label {
            Text(confirmed
                 ? "Inspector confirmed a close-up concrete surface. This confirmation is not proof that the image suits the model."
                 : "No concrete-surface confirmation was recorded for this region. Treat the AI result with extra caution.")
                .font(AEGISFont.caption)
                .fixedSize(horizontal: false, vertical: true)
        } icon: {
            Image(systemName: confirmed ? "person.fill.checkmark" : "exclamationmark.triangle")
                .foregroundStyle(confirmed ? AEGISColor.verified : AEGISColor.pending)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("scopeConfirmationNote")
    }
}

/// Read-only presentation of an AI result, visually marked as model output.
struct ClassificationSummary: View {
    let predictedLabel: CrackLabel
    let crackScore: Double
    let threshold: Double
    let modelVersion: String

    var body: some View {
        VStack(alignment: .leading, spacing: AEGISSpacing.s) {
            HStack {
                StatusBadge(text: "AI output", systemImage: "cpu", tint: AEGISColor.aiContent)
                Spacer()
                Text(predictedLabel.displayName)
                    .font(.title2.weight(.semibold))
                    .foregroundStyle(predictedLabel == .crack ? AEGISColor.crack : AEGISColor.noCrack)
                    .accessibilityIdentifier("aiPredictedLabel")
            }
            CrackScoreView(crackScore: crackScore, threshold: threshold)
            Text("The score is the model's output for the selected region, not a calibrated probability or a safety assessment.")
                .font(AEGISFont.caption).foregroundStyle(.secondary)
            Text("Model \(modelVersion)").font(AEGISFont.caption.monospaced()).foregroundStyle(.secondary)
        }
        .padding(.vertical, AEGISSpacing.xs)
    }
}
