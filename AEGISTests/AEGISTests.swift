//
//  AEGISTests.swift
//  AEGISTests
//
//  Created by Sumit Chourasia on 21/11/26.
//

import Foundation
import Testing
@testable import AEGIS

struct AEGISTests {

    /// Verifies the unit-test bundle is hosted by, and can link against, the app module.
    @Test func appModuleIsLinked() {
        #expect(Bundle.main.bundleIdentifier == "local.aegis.dev")
    }

}
