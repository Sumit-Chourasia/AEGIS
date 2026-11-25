//
//  DesignSystem.swift
//  AEGIS
//
//  Small, consistent design system built on native SwiftUI: semantic system colours (light
//  and dark mode), Dynamic Type text styles, an 8-point spacing scale and a few components.
//

import SwiftUI

enum AEGISSpacing {
    static let xxs: CGFloat = 2
    static let xs: CGFloat = 4
    static let s: CGFloat = 8
    static let m: CGFloat = 12
    static let l: CGFloat = 16
    static let xl: CGFloat = 24
    static let xxl: CGFloat = 32
}

enum AEGISRadius {
    static let small: CGFloat = 6
    static let medium: CGFloat = 10
}

enum AEGISColor {
    static let accent = Color.accentColor
    static let surface = Color(uiColor: .secondarySystemGroupedBackground)
    static let groupedBackground = Color(uiColor: .systemGroupedBackground)
    static let secondaryText = Color.secondary
    /// AI-generated content is marked in indigo so it is never mistaken for inspector input.
    static let aiContent = Color.indigo
    static let verified = Color.green
    static let pending = Color.orange
    static let crack = Color.red
    static let noCrack = Color.teal

    static func severity(_ severity: Severity) -> Color {
        switch severity {
        case .notAssessed: .secondary
        case .low: .yellow
        case .medium: .orange
        case .high: .red
        case .critical: .purple
        }
    }
}

enum AEGISFont {
    static let screenTitle = Font.largeTitle.weight(.bold)
    static let sectionTitle = Font.headline
    static let body = Font.body
    static let metadata = Font.footnote
    static let caption = Font.caption
    static let metric = Font.title.weight(.semibold).monospacedDigit()
}

// MARK: - Components

/// A compact, accessible status capsule (colour plus text, never colour alone).
struct StatusBadge: View {
    let text: String
    let systemImage: String
    let tint: Color

    var body: some View {
        Label(text, systemImage: systemImage)
            .font(AEGISFont.caption.weight(.semibold))
            .padding(.horizontal, AEGISSpacing.s)
            .padding(.vertical, AEGISSpacing.xs)
            .foregroundStyle(tint)
            .background(tint.opacity(0.12), in: Capsule())
            .accessibilityElement(children: .combine)
    }
}

/// Mandatory explanation shown wherever AI output is displayed.
struct AIAssistanceNotice: View {
    var compact = false

    var body: some View {
        Label {
            Text(compact
                 ? "AI-assisted crack classification. Requires inspector verification."
                 : "AI-assisted crack / no-crack classification of the selected region. It is not a structural safety assessment, crack measurement or engineering certification, and every result requires inspector verification.")
                .font(AEGISFont.metadata)
                .fixedSize(horizontal: false, vertical: true)
        } icon: {
            Image(systemName: "exclamationmark.shield")
                .foregroundStyle(AEGISColor.aiContent)
        }
        .accessibilityElement(children: .combine)
    }
}

/// A labelled metric for the dashboard.
struct MetricTile: View {
    let title: String
    let value: Int
    let systemImage: String
    var tint: Color = AEGISColor.accent

    var body: some View {
        VStack(alignment: .leading, spacing: AEGISSpacing.xs) {
            Label(title, systemImage: systemImage)
                .font(AEGISFont.metadata)
                .foregroundStyle(.secondary)
            Text(value, format: .number)
                .font(AEGISFont.metric)
                .foregroundStyle(tint)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(AEGISSpacing.m)
        .background(AEGISColor.surface, in: RoundedRectangle(cornerRadius: AEGISRadius.medium))
        .accessibilityElement(children: .combine)
    }
}

/// Shows the crack score against the decision threshold without implying a probability.
struct CrackScoreView: View {
    let crackScore: Double
    let threshold: Double

    var body: some View {
        VStack(alignment: .leading, spacing: AEGISSpacing.xs) {
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.secondary.opacity(0.2))
                    Capsule().fill(crackScore >= threshold ? AEGISColor.crack : AEGISColor.noCrack)
                        .frame(width: max(4, geo.size.width * crackScore))
                    Rectangle().fill(Color.primary)
                        .frame(width: 2)
                        .offset(x: geo.size.width * threshold - 1)
                }
            }
            .frame(height: 10)
            HStack {
                Text("Model crack score \(crackScore, format: .number.precision(.fractionLength(3)))")
                Spacer()
                Text("Threshold \(threshold, format: .number.precision(.fractionLength(2)))")
            }
            .font(AEGISFont.caption.monospacedDigit())
            .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Model crack score \(crackScore.formatted(.number.precision(.fractionLength(3)))), decision threshold \(threshold.formatted(.number.precision(.fractionLength(2))))")
    }
}
