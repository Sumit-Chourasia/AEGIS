//
//  AEGISApp.swift
//  AEGIS
//
//  Created by Sumit Chourasia on 21/11/26.
//

import SwiftData
import SwiftUI

@main
struct AEGISApp: App {
    @State private var services = AppServices.live()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(services)
                .task { await services.loadModel() }
        }
        .modelContainer(services.modelContainer)
    }
}
