#!/usr/bin/env python3
"""
Select one representative/main repository per project from company project CSVs.

The goal is to choose repositories that best represent the real project body for
longitudinal analysis, rather than documentation, examples, quickstarts, or
infrastructure-only helpers.
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


BASE_DIR = Path(__file__).resolve().parent
ACTIVE_CSV = BASE_DIR / "active_company_projects.csv"
INACTIVE_CSV = BASE_DIR / "inactive_company_projects.csv"
MAIN_OUT = BASE_DIR / "main_repo_selection.csv"
AUDIT_OUT = BASE_DIR / "main_repo_candidates_audit.csv"
ANALYSIS_OUT = BASE_DIR / "main_repo_selected_for_analysis.csv"
MANUAL_OUT = BASE_DIR / "main_repo_manual_review.csv"
SUMMARY_OUT = BASE_DIR / "main_repo_selection_summary.txt"


ROLE_PRIORITY = {
    "core_impl": 100,
    "runtime_engine": 90,
    "sdk": 82,
    "language_binding": 76,
    "user_facing_tool": 72,
    "cli_tool": 66,
    "plugin": 58,
    "ui_component": 50,
    "infra_lib": 42,
    "test_tool": 34,
    "docs": 28,
    "website": 26,
    "sample": 8,
    "quickstart": 7,
    "template": 6,
    "legacy": 5,
    "unknown": 20,
}


UMBRELLA_ORGS = {
    "google",
    "microsoft",
    "intel",
    "oracle",
    "jetbrains",
    "apple",
    "tencent",
}


# These owners contain many unrelated or semi-related projects. If a repository
# is not caught by a manual family rule, keep it as its own project group.
SPLIT_UNMATCHED_OWNERS = UMBRELLA_ORGS | {
    "azure",
    "canonical",
    "citusdata",
    "dotnet",
    "gametechdev",
    "officedev",
    "oracle-samples",
    "redhat-cip",
    "redhatgov",
    "redhatofficial",
    "redhatqe",
    "ubuntu",
    "xamarin",
}


# Owners whose repositories are typically one product ecosystem, so one selected
# representative is expected for the owner unless a manual project_group says
# otherwise.
OWNER_GROUPS = {
    "angular": "angular",
    "ansible": "ansible",
    "ansible-lockdown": "ansible-lockdown",
    "azure": "azure",
    "bazelbuild": "bazel",
    "canonicalltd": "subiquity",
    "canonical": "canonical",
    "centos": "centos",
    "ceph": "ceph",
    "chromium": "chromium",
    "crosswalk-project": "crosswalk",
    "dart-lang": "dart",
    "dotnet": "dotnet",
    "firebase": "firebase",
    "flutter": "flutter",
    "golang": "go",
    "google-deepmind": "google-deepmind",
    "googleapis": "googleapis",
    "graalvm": "graalvm",
    "grpc": "grpc",
    "hudson": "hudson",
    "intelsdi-x": "snap",
    "jetbrains-research": "jetbrains-research",
    "keycloak": "keycloak",
    "kotlin": "kotlin",
    "ktorio": "ktor",
    "kubernetes": "kubernetes",
    "lxc": "lxc",
    "manageiq": "manageiq",
    "microsoftgraph": "microsoftgraph",
    "mono": "mono",
    "msys2": "msys2",
    "mysql": "mysql",
    "nuget": "nuget",
    "officedev": "officedev",
    "openshift": "openshift",
    "oracle-samples": "oracle-samples",
    "patternfly": "patternfly",
    "polymer": "polymer",
    "powershell": "powershell",
    "protocolbuffers": "protobuf",
    "pulp": "pulp",
    "pwa-builder": "pwabuilder",
    "redhat-cip": "redhat-cip",
    "redhatgov": "redhatgov",
    "redhatofficial": "redhatofficial",
    "redhatproductsecurity": "redhatproductsecurity",
    "redhatqe": "redhatqe",
    "spacewalkproject": "spacewalk",
    "squirrel": "squirrel",
    "swift": "swift",
    "tensorflow": "tensorflow",
    "ubuntu": "ubuntu",
    "undertow-io": "undertow",
    "wildfly": "wildfly",
    "xamarin": "xamarin",
    "zendframework": "zendframework",
    "zendtech": "zendtech",
}


# Manual project groups prevent large company umbrella orgs from being collapsed
# into one impossible "Google" or "Microsoft" project. They also group obvious
# component families such as google/vim-*.
MANUAL_PROJECT_GROUPS = {
    # Google umbrella repo families.
    ("google", "vim-codefmt"): "google-vim-plugins",
    ("google", "vim-colorscheme-primary"): "google-vim-plugins",
    ("google", "vim-coverage"): "google-vim-plugins",
    ("google", "vim-ft-bzl"): "google-vim-plugins",
    ("google", "vim-ft-go"): "google-vim-plugins",
    ("google", "vim-ft-vroom"): "google-vim-plugins",
    ("google", "vim-glaive"): "google-vim-plugins",
    ("google", "vim-jsonnet"): "google-vim-plugins",
    ("google", "vim-maktaba"): "google-vim-plugins",
    ("google", "vim-searchindex"): "google-vim-plugins",
    ("google", "vim-syncopate"): "google-vim-plugins",
    ("google", "vimdoc"): "google-vim-plugins",
    ("google", "closure-compiler"): "closure-tools",
    ("google", "closure-compiler-npm"): "closure-tools",
    ("google", "closure-library"): "closure-tools",
    ("google", "closure-linter"): "closure-tools",
    ("google", "closure-stylesheets"): "closure-tools",
    ("google", "closure-templates"): "closure-tools",
    ("google", "protobuf-gradle-plugin"): "protobuf-gradle-plugin",
    ("google", "protobuf.dart"): "protobuf-dart",
    ("google", "googleapis.dart"): "googleapis-dart",
    ("google", "vector_math.dart"): "vector_math-dart",
    ("google", "built_value.dart"): "built-value-dart",
    ("google", "built_collection.dart"): "built-value-dart",
    ("google", "webdriver.dart"): "webdriver-dart",
    ("google", "webkit_inspection_protocol.dart"): "webkit-inspection-protocol-dart",
    ("google", "quiver-dart"): "quiver-dart",
    ("google", "grinder.dart"): "grinder-dart",
    ("google", "uri.dart"): "uri-dart",
    ("google", "reflectable.dart"): "reflectable-dart",
    # Azure families.
    ("azure", "azure-sdk-for-net"): "azure-sdk",
    ("azure", "azure-sdk-for-python"): "azure-sdk",
    ("azure", "azure-sdk-for-go"): "azure-sdk",
    ("azure", "azure-sdk-for-node"): "azure-sdk",
    ("azure", "azure-sdk-for-php"): "azure-sdk",
    ("azure", "azure-sdk-for-ruby"): "azure-sdk",
    ("azure", "azure-powershell"): "azure-powershell",
    ("azure", "autorest"): "autorest",
    ("azure", "azure-functions-host"): "azure-functions",
    ("azure", "azure-webjobs-sdk"): "azure-webjobs-sdk",
    ("azure", "azure-webjobs-sdk-extensions"): "azure-webjobs-sdk",
    ("azure", "azure-quickstart-templates"): "azure-quickstart-templates",
    ("azure", "azure-rest-api-specs"): "azure-rest-api-specs",
    # OfficeDev sample-heavy org.
    ("officedev", "open-xml-sdk"): "open-xml-sdk",
    ("officedev", "open-xml-powertools"): "open-xml-sdk",
    ("officedev", "ews-java-api"): "exchange-web-services",
    ("officedev", "ews-managed-api"): "exchange-web-services",
    ("officedev", "generator-office"): "office-addins",
    ("officedev", "office-add-in-samples"): "office-addins",
    # Dotnet major projects.
    ("dotnet", "aspnetcore"): "aspnetcore",
    ("dotnet", "aspnetcore.docs"): "aspnetcore",
    ("dotnet", "roslyn"): "roslyn",
    ("dotnet", "roslyn-analyzers"): "roslyn",
    ("dotnet", "runtime"): "dotnet-runtime",
    ("dotnet", "core"): "dotnet-runtime",
    ("dotnet", "coreclr"): "dotnet-runtime",
    ("dotnet", "corefx"): "dotnet-runtime",
    ("dotnet", "efcore"): "entity-framework",
    ("dotnet", "ef6"): "entity-framework",
    ("dotnet", "orleans"): "orleans",
    ("dotnet", "fsharp"): "fsharp",
    ("dotnet", "msbuild"): "msbuild",
    ("dotnet", "benchmarkdotnet"): "benchmarkdotnet",
    ("dotnet", "docfx"): "docfx",
    ("dotnet", "reactive"): "reactive",
    ("dotnet", "wcf"): "wcf",
    ("dotnet", "open-xml-sdk"): "open-xml-sdk",
    ("dotnet", "vscode-csharp"): "vscode-csharp",
    ("dotnet", "dotnet-docker"): "dotnet-docker",
    ("dotnet", "docs"): "dotnet-docs",
    # JetBrains product families.
    ("jetbrains", "intellij-community"): "intellij-platform",
    ("jetbrains", "intellij-sdk-docs"): "intellij-platform",
    ("jetbrains", "intellij-platform-gradle-plugin"): "intellij-platform",
    ("jetbrains", "gradle-intellij-plugin"): "intellij-platform",
    ("jetbrains", "intellij-samples"): "intellij-platform",
    ("jetbrains", "ideavim"): "ideavim",
    ("jetbrains", "exposed"): "exposed",
    ("jetbrains", "xodus"): "xodus",
    ("jetbrains", "mps"): "mps",
    ("jetbrains", "intellij-scala"): "intellij-scala",
    ("jetbrains", "resharper-unity"): "resharper-unity",
    ("jetbrains", "kotlin-web-site"): "kotlin-website",
    # Microsoft umbrella repo families.
    ("microsoft", "vscode"): "vscode",
    ("microsoft", "vscode-extension-samples"): "vscode",
    ("microsoft", "vscode-generator-code"): "vscode",
    ("microsoft", "vscode-vsce"): "vscode",
    ("microsoft", "vscode-eslint"): "vscode-eslint",
    ("microsoft", "vscode-docker"): "vscode-docker",
    ("microsoft", "vscode-languageserver-node"): "vscode-languageserver",
    ("microsoft", "vscode-go"): "vscode-go",
    ("microsoft", "vscode-chrome-debug"): "vscode-chrome-debug",
    ("microsoft", "typescript"): "typescript",
    ("microsoft", "typescript-handbook"): "typescript",
    ("microsoft", "typescript-sublime-plugin"): "typescript",
    ("microsoft", "tslib"): "typescript",
    ("microsoft", "react-native-windows"): "react-native-windows",
    ("microsoft", "react-native-code-push"): "code-push",
    ("microsoft", "code-push"): "code-push",
    ("microsoft", "windows-universal-samples"): "windows-samples",
    ("microsoft", "windows-driver-samples"): "windows-driver-samples",
    ("microsoft", "directx-graphics-samples"): "directx-samples",
    ("microsoft", "directxtk"): "directx-toolkit",
    ("microsoft", "directxtex"): "directxtex",
    ("microsoft", "wpf-samples"): "wpf-samples",
    ("microsoft", "win2d"): "win2d",
    ("microsoft", "cpprestsdk"): "cpprestsdk",
    ("microsoft", "gsl"): "gsl",
    ("microsoft", "perfview"): "perfview",
    ("microsoft", "referencesource"): "referencesource",
    ("microsoft", "cntk"): "cntk",
    ("microsoft", "bond"): "bond",
    ("microsoft", "ptvs"): "ptvs",
    ("microsoft", "clrmd"): "clrmd",
    ("microsoft", "microsoft.io.recyclablememorystream"): "recyclable-memory-stream",
    ("microsoft", "powerbi-javascript"): "powerbi-javascript",
    ("microsoft", "azure-pipelines-tasks"): "azure-pipelines-tasks",
    ("microsoft", "azure-pipelines-task-lib"): "azure-pipelines-tasks",
    ("microsoft", "nodejstools"): "nodejstools",
    ("microsoft", "applicationinsights-dotnet"): "applicationinsights",
    ("microsoft", "applicationinsights-js"): "applicationinsights",
    ("microsoft", "applicationinsights-java"): "applicationinsights",
    ("microsoft", "applicationinsights-node.js"): "applicationinsights",
    ("microsoft", "applicationinsights-python"): "applicationinsights",
    ("microsoft", "applicationinsights-go"): "applicationinsights",
    ("microsoft", "applicationinsights-android"): "applicationinsights",
    ("microsoft", "applicationinsights-ios"): "applicationinsights",
    ("microsoft", "applicationinsights-xamarin"): "applicationinsights",
    ("microsoft", "applicationinsights-aspnetcore"): "applicationinsights",
    ("microsoft", "applicationinsights-cpp"): "applicationinsights",
    ("microsoft", "applicationinsights-docker"): "applicationinsights",
    ("microsoft", "applicationinsights-dotnet-server"): "applicationinsights",
    ("microsoft", "applicationinsights-osx"): "applicationinsights",
    ("microsoft", "applicationinsights-php"): "applicationinsights",
    ("microsoft", "applicationinsights-ruby"): "applicationinsights",
    ("microsoft", "applicationinsights-wordpress"): "applicationinsights",
    ("microsoft", "applicationinsights-sdk-labs"): "applicationinsights",
    ("microsoft", "moodle-auth_oidc"): "moodle",
    ("microsoft", "moodle-block_microsoft"): "moodle",
    ("microsoft", "moodle-local_microsoftservices"): "moodle",
    ("microsoft", "moodle-local_o365"): "moodle",
    ("microsoft", "moodle-local_office365"): "moodle",
    ("microsoft", "moodle-local_onenote"): "moodle",
    ("microsoft", "moodle-repository_office365"): "moodle",
    ("microsoft", "moodle-assignfeedback_onenote"): "moodle",
    ("microsoft", "moodle-assignsubmission_onenote"): "moodle",
    ("microsoft", "o365-moodle"): "moodle",
    # Apple/Swift.
    ("apple", "swift"): "swift",
    ("apple", "swift-package-manager"): "swift",
    ("apple", "swift-corelibs-foundation"): "swift",
    ("apple", "swift-corelibs-libdispatch"): "swift",
    ("apple", "swift-corelibs-xctest"): "swift",
    ("apple", "swift-llbuild"): "swift",
    ("apple", "swift-clang"): "swift",
    ("apple", "swift-lldb"): "swift",
    ("apple", "cups"): "cups",
    # Tencent.
    ("tencent", "rapidjson"): "rapidjson",
    ("tencent", "omi"): "omi",
    ("tencent", "mleaksfinder"): "mleaksfinder",
    ("tencent", "tsf"): "tsf",
    ("tencent", "tscancode"): "tscancode",
}


# Full-name overrides for repositories that are clear main representatives.
MAIN_REPO_OVERRIDES = {
    "angular/angular",
    "ansible/ansible",
    "azure/azure-sdk-for-net",
    "bazelbuild/bazel",
    "ceph/ceph",
    "chromium/chromium",
    "crosswalk-project/crosswalk",
    "dart-lang/sdk",
    "dotnet/aspnetcore",
    "dotnet/roslyn",
    "dotnet/core",
    "dotnet/efcore",
    "firebase/firebase-tools",
    "flutter/flutter",
    "golang/go",
    "google/closure-compiler",
    "google/vim-codefmt",
    "googleapis/google-api-nodejs-client",
    "grpc/grpc",
    "grpc/grpc-go",
    "intelsdi-x/snap",
    "jetbrains/intellij-community",
    "kotlin/kotlin",
    "ktorio/ktor",
    "kubernetes/kubernetes",
    "lxc/lxc",
    "manageiq/manageiq",
    "mono/mono",
    "mysql/mysql-server",
    "nuget/nugetgallery",
    "openshift/origin",
    "openjdk/jdk",
    "patternfly/patternfly",
    "polymer/polymer",
    "protocolbuffers/protobuf",
    "pulp/pulp",
    "squirrel/squirrel.windows",
    "tensorflow/tensorflow",
    "undertow-io/undertow",
    "wildfly/wildfly",
}


EXPECTED_MAIN_REPOS_BY_GROUP = {
    "Google::bazel": ["bazelbuild/bazel"],
    "Google::chromium": ["chromium/chromium"],
    "Google::firebase": [
        "firebase/firebase-js-sdk",
        "firebase/firebase-android-sdk",
        "firebase/firebase-ios-sdk",
    ],
    "Google::google-vim-plugins": ["google/vim-codefmt"],
    "Google::grpc": ["grpc/grpc"],
    "Google::polymer": ["polymer/polymer"],
    "JetBrains::kotlin": ["kotlin/kotlin"],
    "Oracle::graalvm": ["oracle/graal", "graalvm/graalvm-ce-builds"],
    "RedHat::keycloak": ["keycloak/keycloak"],
    "RedHat::patternfly": ["patternfly/patternfly"],
    "Zend::zendframework": ["zendframework/zendframework"],
}


REVIEWED_FAMILY_GROUPS = {
    "Microsoft::applicationinsights",
    "Microsoft::azure-batch",
    "Microsoft::azure-devops",
    "Microsoft::azure-documentdb-cosmos",
    "Microsoft::azure-iot",
    "Microsoft::azure-mobile",
    "Microsoft::azure-notificationhubs",
    "Microsoft::azure-pipelines-tasks",
    "Microsoft::azure-storage",
    "Microsoft::moodle",
    "Microsoft::office-addins",
    "Microsoft::vscode",
}


ROLE_OVERRIDES = {
    "angular/angular": "core_impl",
    "angular/angular.js": "legacy",
    "angular/angular-cli": "cli_tool",
    "angular/quickstart": "quickstart",
    "apple/swift": "core_impl",
    "apple/cups": "core_impl",
    "azure/azure-sdk-for-net": "sdk",
    "azure/azure-sdk-for-python": "sdk",
    "azure/azure-sdk-for-go": "sdk",
    "azure/azure-sdk-for-node": "sdk",
    "azure/azure-powershell": "cli_tool",
    "azure/azure-quickstart-templates": "quickstart",
    "azure/azure-iot-arduino": "language_binding",
    "azure/azure-iot-predictive-maintenance": "sample",
    "azure/azure-iot-protocol-gateway": "core_impl",
    "azure/azure-iot-remote-monitoring": "user_facing_tool",
    "azure/azure-mobile-apps": "core_impl",
    "azure/azure-mobile-engagement-cordova": "plugin",
    "azure/azure-mobile-services-cordova": "plugin",
    "azure/azure-mobile-services-quickstarts": "quickstart",
    "azure/azure-storage-android": "language_binding",
    "azure/azure-storage-cpp": "language_binding",
    "azure/azure-storage-ios": "language_binding",
    "azure/azure-storage-net": "language_binding",
    "azure/azure-storage-net-data-movement": "language_binding",
    "azure/azure-storage-node": "language_binding",
    "azure/azure-storage-python": "language_binding",
    "bazelbuild/bazel": "core_impl",
    "ceph/ceph": "core_impl",
    "ceph/ceph-ansible": "cli_tool",
    "chromium/chromium": "core_impl",
    "dart-lang/sdk": "core_impl",
    "dotnet/aspnetcore": "core_impl",
    "dotnet/roslyn": "core_impl",
    "dotnet/core": "core_impl",
    "dotnet/efcore": "core_impl",
    "dotnet/aspnetcore.docs": "docs",
    "firebase/firebase-tools": "cli_tool",
    "firebase/firebaseui-android": "ui_component",
    "firebase/firebaseui-ios": "ui_component",
    "flutter/flutter": "core_impl",
    "flutter/engine": "runtime_engine",
    "flutter/website": "website",
    "golang/go": "core_impl",
    "google/closure-compiler": "core_impl",
    "google/vim-codefmt": "plugin",
    "google/vim-maktaba": "infra_lib",
    "google/vim-glaive": "infra_lib",
    "googleapis/google-api-nodejs-client": "sdk",
    "grpc/grpc": "core_impl",
    "grpc/grpc-go": "language_binding",
    "grpc/grpc-java": "language_binding",
    "jetbrains/intellij-community": "core_impl",
    "kubernetes/kubernetes": "core_impl",
    "kubernetes/dashboard": "ui_component",
    "microsoft/azure-devops-intellij": "plugin",
    "microsoft/azure-devops-node-api": "sdk",
    "mysql/mysql-server": "core_impl",
    "openjdk/jdk": "core_impl",
    "openshift/origin": "core_impl",
    "protocolbuffers/protobuf": "core_impl",
    "tensorflow/tensorflow": "core_impl",
    "wildfly/wildfly": "core_impl",
    "wildfly/quickstart": "quickstart",
}


SELECTION_TYPE_BY_ROLE = {
    "core_impl": "canonical_main_repo",
    "runtime_engine": "representative_core_repo",
    "sdk": "representative_sdk_repo",
    "language_binding": "representative_sdk_repo",
    "user_facing_tool": "representative_user_tool",
    "cli_tool": "representative_user_tool",
    "plugin": "plugin_project_main",
    "ui_component": "representative_component_repo",
    "infra_lib": "representative_infra_repo",
    "test_tool": "representative_tool_repo",
    "docs": "docs_only_representative",
    "website": "website_only_representative",
    "sample": "sample_only_representative",
    "quickstart": "sample_only_representative",
    "template": "sample_only_representative",
    "legacy": "legacy_main_repo",
    "unknown": "representative_repo",
}


def lower_bool(value: str) -> bool:
    return str(value).strip().lower() == "true"


def to_int(value: str) -> int:
    try:
        if value is None or value == "":
            return 0
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def split_name(full_name: str) -> Tuple[str, str]:
    owner, repo = full_name.split("/", 1)
    return owner.lower(), repo.lower()


def normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def token_text(row: Dict[str, str]) -> str:
    parts = [
        row.get("name", ""),
        row.get("homepage", ""),
        row.get("mainLanguage", ""),
        row.get("topics", ""),
    ]
    return " ".join(parts).lower()


def has_any(text: str, patterns: Iterable[str]) -> bool:
    return any(p in text for p in patterns)


def read_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path, status in ((ACTIVE_CSV, "Active"), (INACTIVE_CSV, "Inactive")):
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row = dict(row)
                row["project_status"] = status
                owner, repo = split_name(row["name"])
                row["owner"] = owner
                row["repo"] = repo
                row["repo_url"] = f"https://github.com/{row['name']}"
                rows.append(row)
    return rows


def infer_project_group(row: Dict[str, str]) -> str:
    owner, repo = row["owner"], row["repo"]
    microsoft_family = infer_microsoft_family(owner, repo)
    if microsoft_family:
        return f"{row['company_name']}::{microsoft_family}"

    manual = MANUAL_PROJECT_GROUPS.get((owner, repo))
    if manual:
        return f"{row['company_name']}::{manual}"

    if owner in SPLIT_UNMATCHED_OWNERS:
        return f"{row['company_name']}::{repo}"

    if owner in OWNER_GROUPS:
        return f"{row['company_name']}::{OWNER_GROUPS[owner]}"

    # Large company umbrella owners should be split by repository unless a
    # manual family rule above says otherwise.
    if owner in UMBRELLA_ORGS:
        return f"{row['company_name']}::{repo}"

    return f"{row['company_name']}::{owner}"


def infer_microsoft_family(owner: str, repo: str) -> str:
    if owner not in {"microsoft", "azure", "officedev", "dotnet", "powershell"}:
        return ""

    repo_norm = repo.lower()
    if repo_norm.startswith("vscode"):
        return "vscode"

    if owner == "azure":
        azure_prefix_groups = [
            ("azure-storage-", "azure-storage"),
            ("azure-mobile-", "azure-mobile"),
            ("azure-documentdb-", "azure-documentdb-cosmos"),
            ("azure-cosmosdb-", "azure-documentdb-cosmos"),
            ("azure-cosmos-", "azure-documentdb-cosmos"),
            ("azure-batch-", "azure-batch"),
            ("azure-iot-", "azure-iot"),
            ("azure-notificationhubs", "azure-notificationhubs"),
        ]
        for prefix, group in azure_prefix_groups:
            if repo_norm.startswith(prefix):
                return group

    if owner == "microsoft":
        if repo_norm.startswith("azure-devops-"):
            return "azure-devops"
        if repo_norm.startswith("azure-pipelines-"):
            return "azure-pipelines-tasks"

    if owner == "officedev":
        office_prefixes = (
            "office-365",
            "office-add-in",
            "office-js",
            "office-inspectors",
            "o365-",
            "outlook-add-in",
            "outlook-sdk",
            "word-add-in",
            "excel-add-in",
            "mail-api",
            "php-app-for-sharepoint",
            "pnp-officeaddins",
            "generator-office",
            "xblock-officemix",
        )
        if repo_norm.startswith(office_prefixes):
            return "office-addins"

    return ""


def infer_role(row: Dict[str, str], project_short: str) -> Tuple[str, List[str]]:
    full = f"{row['owner']}/{row['repo']}"
    if full in ROLE_OVERRIDES:
        return ROLE_OVERRIDES[full], ["role_override"]

    repo = row["repo"]
    text = token_text(row)
    reasons: List[str] = []

    sample_terms = [
        "sample",
        "samples",
        "example",
        "examples",
        "demo",
        "demos",
        "workshop",
        "tutorial",
        "lab",
        "labs",
        "quickstart",
        "starter",
        "seed",
        "template",
        "boilerplate",
        "cookbook",
    ]
    if has_any(repo, sample_terms) or has_any(text, ["code-sample", "connect-rest-sample"]):
        if "quickstart" in repo:
            return "quickstart", ["repo_name_quickstart"]
        if "template" in repo or "starter" in repo or "seed" in repo:
            return "template", ["repo_name_template_or_starter"]
        return "sample", ["repo_name_sample_or_demo"]

    website_terms = [
        "website",
        "web-site",
        "web_site",
        "homepage",
        "github.io",
        ".org",
    ]
    docs_terms = ["docs", "documentation", "devguide", "handbook"]
    if has_any(repo, website_terms):
        return "website", ["repo_name_website"]
    if has_any(repo, docs_terms) or "documentation" in row.get("topics", "").lower():
        return "docs", ["repo_name_or_topic_docs"]

    if lower_bool(row.get("isArchived", "")) or row["project_status"] == "Inactive":
        if has_any(repo, ["legacy", "deprecated", "old"]):
            return "legacy", ["archived_or_inactive_legacy_name"]

    if full in MAIN_REPO_OVERRIDES:
        return "core_impl", ["main_repo_override"]

    if repo in {project_short, normalized(project_short)}:
        return "core_impl", ["repo_name_matches_project_group"]

    core_names = {
        "core",
        "runtime",
        "engine",
        "sdk",
        "server",
        "framework",
        "compiler",
        "language",
        "platform",
    }
    if repo in core_names:
        return "core_impl", ["generic_core_repo_name"]

    if has_any(repo, ["runtime", "engine", "vm", "compiler", "coreclr", "corefx"]):
        return "runtime_engine", ["runtime_engine_name"]

    sdk_terms = [
        "sdk",
        "client",
        "api-client",
        "api-java",
        "api-python",
        "api-node",
        "api-php",
        "api-ruby",
        "api-go",
        "cloud-go",
        "cloud-java",
        "cloud-python",
        "cloud-node",
        "cloud-dotnet",
        "cloud-php",
        "cloud-ruby",
        "auth-library",
    ]
    if has_any(repo, sdk_terms) or has_any(text, ["sdk", "client-library", "client libraries"]):
        if re.search(r"-(go|java|python|nodejs|node|php|ruby|dotnet|net|android|ios|objc|cpp|csharp)$", repo):
            return "language_binding", ["language_specific_sdk_or_client"]
        return "sdk", ["sdk_or_client_name"]

    if has_any(repo, ["cli", "command-line", "tools", "tool", "powershell"]):
        return "cli_tool", ["cli_or_tool_name"]

    if has_any(repo, ["plugin", "extension", "addon", "add-in", "addins", "vim-", "intellij-", "vscode-"]):
        return "plugin", ["plugin_or_extension_name"]

    if has_any(repo, ["ui", "material", "component", "components", "design"]):
        return "ui_component", ["ui_component_name"]

    if has_any(repo, ["test", "testing", "benchmark", "benchmarks", "ci", "buildbot", "buildtools"]):
        return "test_tool", ["test_or_build_tool_name"]

    if has_any(repo, ["lib", "libs", "common", "utils", "utilities", "helper", "helpers"]):
        return "infra_lib", ["library_or_utility_name"]

    if has_any(text, ["framework", "database", "compiler", "runtime", "server"]):
        reasons.append("topic_suggests_core_product")
        return "core_impl", reasons

    if has_any(text, ["plugin", "extension"]):
        return "plugin", ["topic_suggests_plugin"]

    return "unknown", ["no_clear_rule"]


def status_score(row: Dict[str, str]) -> float:
    score = 0.0
    if row["project_status"] == "Active":
        score += 10.0
    if lower_bool(row.get("isFork", "")):
        score -= 100.0
    if lower_bool(row.get("isArchived", "")):
        score -= 50.0
    if lower_bool(row.get("isDisabled", "")) or lower_bool(row.get("isLocked", "")):
        score -= 100.0
    return score


def score_candidate(row: Dict[str, str], role: str, reasons: List[str]) -> Tuple[float, List[str]]:
    score_reasons = list(reasons)
    score = float(ROLE_PRIORITY.get(role, ROLE_PRIORITY["unknown"]))

    if f"{row['owner']}/{row['repo']}" in MAIN_REPO_OVERRIDES:
        score += 80.0
        score_reasons.append("selected_main_override_bonus")

    score += status_score(row)

    stars = to_int(row.get("stargazers", ""))
    forks = to_int(row.get("forks", ""))
    contributors = to_int(row.get("contributors", ""))
    issues = to_int(row.get("totalIssues", ""))
    prs = to_int(row.get("totalPullRequests", ""))
    commits = to_int(row.get("commits", ""))
    code_lines = to_int(row.get("codeLines", ""))

    score += math.log1p(stars) * 4.0
    score += math.log1p(forks) * 2.0
    score += math.log1p(contributors) * 4.0
    score += math.log1p(issues + prs) * 2.5
    score += math.log1p(commits) * 1.0
    score += math.log1p(code_lines) * 0.4

    if role in {"sample", "quickstart", "template", "docs", "website"}:
        score -= 35.0
        score_reasons.append("non_core_penalty")
    if role == "infra_lib":
        score -= 10.0
        score_reasons.append("infra_lib_penalty")

    return round(score, 4), score_reasons


def manual_required(group_rows: List[Dict[str, str]], selected: Dict[str, str]) -> Tuple[bool, str]:
    roles = {r["repo_role"] for r in group_rows}
    group_size = len(group_rows)
    selected_role = selected["repo_role"]
    if selected["project_group"] in REVIEWED_FAMILY_GROUPS:
        return False, ""
    if group_size == 1:
        if selected_role in {"unknown", "sample", "quickstart", "template", "docs", "website"}:
            return True, "single_candidate_but_role_is_not_core"
        return False, ""
    if selected_role in {"unknown", "sample", "quickstart", "template", "docs", "website", "infra_lib"}:
        return True, "selected_role_is_weak_for_main_repo"
    if "core_impl" not in roles and selected_role not in {"sdk", "language_binding", "user_facing_tool", "cli_tool", "plugin"}:
        return True, "no_core_candidate_and_selection_not_strong"
    # If the top two scores are very close and roles differ, flag for inspection.
    sorted_rows = sorted(group_rows, key=lambda r: (-float(r["selection_score"]), r["name"].lower()))
    if len(sorted_rows) >= 2:
        gap = float(sorted_rows[0]["selection_score"]) - float(sorted_rows[1]["selection_score"])
        if gap < 8 and sorted_rows[0]["repo_role"] != sorted_rows[1]["repo_role"]:
            return True, "top_candidates_close_with_different_roles"
    return False, ""


def missing_expected_main(group: str, group_rows: List[Dict[str, str]]) -> Tuple[bool, str]:
    expected = EXPECTED_MAIN_REPOS_BY_GROUP.get(group, [])
    if not expected:
        return False, ""
    present = {r["name"].lower() for r in group_rows}
    if any(repo.lower() in present for repo in expected):
        return False, ""
    return True, "expected_main_repo_missing:" + "|".join(expected)


def selection_reason(row: Dict[str, str], group_rows: List[Dict[str, str]]) -> str:
    role = row["repo_role"]
    if f"{row['owner']}/{row['repo']}" in MAIN_REPO_OVERRIDES:
        return "Known representative repository override; selected as closest project body."
    if role == "core_impl":
        return "Selected because it is classified as the core implementation for the project group."
    if role in {"sdk", "language_binding"}:
        return "Selected as the strongest official SDK/client repository where no single core implementation is available."
    if role == "cli_tool":
        return "Selected as the strongest user-facing tool/CLI repository in this project group."
    if role == "plugin":
        return "Selected as the main plugin repository because the project group is plugin-oriented."
    if role == "user_facing_tool":
        return "Selected as the strongest user-facing tool repository in this group."
    if len(group_rows) == 1:
        return "Only candidate repository available for this project group; manual review may still be needed."
    return "Selected by role priority and repository activity/popularity score."


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = read_rows()
    enriched: List[Dict[str, str]] = []
    groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)

    for row in rows:
        row["project_group"] = infer_project_group(row)
        project_short = row["project_group"].split("::", 1)[1]
        role, reasons = infer_role(row, project_short)
        score, score_reasons = score_candidate(row, role, reasons)
        row["repo_role"] = role
        row["role_reason"] = ";".join(reasons)
        row["selection_score"] = f"{score:.4f}"
        row["score_reason"] = ";".join(score_reasons)
        row["is_selected_main_repo"] = "0"
        row["selection_type"] = ""
        row["selection_reason"] = ""
        row["manual_check_required"] = "0"
        row["manual_check_reason"] = ""
        enriched.append(row)
        groups[row["project_group"]].append(row)

    selected_rows: List[Dict[str, str]] = []
    for group, group_rows in groups.items():
        sorted_rows = sorted(
            group_rows,
            key=lambda r: (
                -float(r["selection_score"]),
                1 if r["project_status"] == "Inactive" else 0,
                r["name"].lower(),
            ),
        )
        selected = sorted_rows[0]
        selected["is_selected_main_repo"] = "1"
        selected["selection_type"] = SELECTION_TYPE_BY_ROLE.get(selected["repo_role"], "representative_repo")
        selected["selection_reason"] = selection_reason(selected, group_rows)
        needs_manual, reason = manual_required(group_rows, selected)
        expected_missing, missing_reason = missing_expected_main(group, group_rows)
        if expected_missing:
            needs_manual = True
            reason = missing_reason
            selected["selection_type"] = "main_repo_missing_from_candidates"
            selected["selection_reason"] = (
                "The expected canonical/main repository is not present in the candidate CSVs; "
                "this selected row is only the best available candidate and should not be used "
                "as the project main repository without manual replacement."
            )
        selected["manual_check_required"] = "1" if needs_manual else "0"
        selected["manual_check_reason"] = reason
        selected["candidate_count_in_group"] = str(len(group_rows))

        # Add group context to every row for audit.
        for idx, candidate in enumerate(sorted_rows, start=1):
            candidate["candidate_rank"] = str(idx)
            candidate["candidate_count_in_group"] = str(len(group_rows))
            candidate["selected_main_repo"] = selected["name"]

        selected_rows.append(selected)

    selected_rows = sorted(selected_rows, key=lambda r: (r["company_name"], r["project_group"], r["name"].lower()))
    enriched = sorted(enriched, key=lambda r: (r["project_group"], int(r.get("candidate_rank", "999999")), r["name"].lower()))

    selected_fields = [
        "company_name",
        "project_group",
        "name",
        "repo_url",
        "project_status",
        "repo_role",
        "selection_type",
        "selection_score",
        "selection_reason",
        "manual_check_required",
        "manual_check_reason",
        "candidate_count_in_group",
        "owner",
        "repo",
        "createdAt",
        "lastCommit",
        "pushedAt",
        "updatedAt",
        "stargazers",
        "forks",
        "contributors",
        "commits",
        "totalIssues",
        "totalPullRequests",
        "mainLanguage",
        "topics",
        "isFork",
        "isArchived",
        "isDisabled",
        "isLocked",
    ]
    audit_fields = [
        "company_name",
        "project_group",
        "candidate_rank",
        "is_selected_main_repo",
        "selected_main_repo",
        "name",
        "repo_url",
        "project_status",
        "repo_role",
        "role_reason",
        "selection_score",
        "score_reason",
        "candidate_count_in_group",
        "owner",
        "repo",
        "createdAt",
        "lastCommit",
        "stargazers",
        "forks",
        "contributors",
        "commits",
        "totalIssues",
        "totalPullRequests",
        "mainLanguage",
        "topics",
        "isFork",
        "isArchived",
        "isDisabled",
        "isLocked",
    ]

    write_csv(MAIN_OUT, selected_rows, selected_fields)
    write_csv(AUDIT_OUT, enriched, audit_fields)

    analysis_rows = [
        row
        for row in selected_rows
        if row["manual_check_required"] == "0"
        and row["selection_type"] != "main_repo_missing_from_candidates"
        and row["repo_role"]
        not in {"sample", "quickstart", "template", "docs", "website", "unknown", "infra_lib"}
        and not lower_bool(row.get("isFork", ""))
        and not lower_bool(row.get("isDisabled", ""))
        and not lower_bool(row.get("isLocked", ""))
    ]
    write_csv(ANALYSIS_OUT, analysis_rows, selected_fields)

    manual_rows = [row for row in selected_rows if row["manual_check_required"] == "1"]
    write_csv(MANUAL_OUT, manual_rows, selected_fields)

    by_company = defaultdict(int)
    by_type = defaultdict(int)
    manual = 0
    weak = 0
    missing = 0
    for row in selected_rows:
        by_company[row["company_name"]] += 1
        by_type[row["selection_type"]] += 1
        manual += row["manual_check_required"] == "1"
        missing += row["selection_type"] == "main_repo_missing_from_candidates"
        weak += row["repo_role"] in {"unknown", "sample", "quickstart", "template", "docs", "website", "infra_lib"}

    with SUMMARY_OUT.open("w", encoding="utf-8") as f:
        f.write("Main repository selection summary\\n")
        f.write("=================================\\n\\n")
        f.write(f"Input repositories: {len(rows)}\\n")
        f.write(f"Project groups selected: {len(selected_rows)}\\n")
        f.write(f"High-confidence analysis rows: {len(analysis_rows)}\\n")
        f.write(f"Manual-check selections: {manual}\\n")
        f.write(f"Expected-main missing selections: {missing}\\n")
        f.write(f"Weak-role selections: {weak}\\n\\n")
        f.write("By company:\\n")
        for company, count in sorted(by_company.items()):
            f.write(f"  {company}: {count}\\n")
        f.write("\\nBy selection type:\\n")
        for selection_type, count in sorted(by_type.items()):
            f.write(f"  {selection_type}: {count}\\n")
        f.write("\\nOutputs:\\n")
        f.write(f"  {MAIN_OUT}\\n")
        f.write(f"  {ANALYSIS_OUT}\\n")
        f.write(f"  {MANUAL_OUT}\\n")
        f.write(f"  {AUDIT_OUT}\\n")

    print(f"Wrote {MAIN_OUT} ({len(selected_rows)} selected project groups)")
    print(f"Wrote {ANALYSIS_OUT} ({len(analysis_rows)} high-confidence selections)")
    print(f"Wrote {MANUAL_OUT} ({len(manual_rows)} manual-review selections)")
    print(f"Wrote {AUDIT_OUT} ({len(enriched)} candidates)")
    print(f"Wrote {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
