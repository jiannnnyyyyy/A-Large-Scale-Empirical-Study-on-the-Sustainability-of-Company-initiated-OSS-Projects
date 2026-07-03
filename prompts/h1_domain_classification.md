# H1 Technical Domain Classification Prompt

You are coding company-initiated open-source software projects for an empirical software engineering study.

## Task

Assign each project to exactly one technical category. Use only the project metadata supplied in the input record. Do not use project survival status, later activity, popularity, or outside knowledge unless the input text explicitly contains that information.

## Technical Categories

1. `cloud_computing`: containers, cloud-native systems, service mesh, distributed deployment platforms, virtualization, cloud services, and infrastructure orchestration.
2. `operating_systems_system_software`: kernels, drivers, desktop or mobile operating systems, low-level system components, device runtimes, and system utilities.
3. `programming_languages_build_tools`: programming languages, compilers, runtimes, package managers, build systems, developer toolchains, and SDK build infrastructure.
4. `artificial_intelligence`: machine learning, deep learning, computer vision, natural language processing, model training, inference, and AI tooling.
5. `big_data`: distributed data processing, streaming systems, ETL, analytics engines, data pipelines, and large-scale computation frameworks.
6. `databases`: SQL or NoSQL databases, key-value stores, distributed storage engines, query engines, and persistence layers.
7. `web_frameworks`: front-end frameworks, UI libraries, rendering engines, web components, browser-facing application frameworks, and mobile/web UI toolkits.
8. `security`: cryptography, secure protocols, authentication, authorization, privacy tooling, vulnerability testing, and security hardening.
9. `testing_operations`: testing frameworks, CI/CD support, profiling, monitoring, diagnostics, release tooling, and operational automation.

## Decision Rules

- Choose the category that best captures the project's primary technical capability.
- Prefer concrete repository evidence such as topics, labels, languages, homepage text, and repository name.
- If multiple categories fit, choose the one that describes the artifact itself rather than the environment where it runs.
- Do not infer a domain only from the initiating company's business domain.
- If evidence is weak, choose the most defensible category and lower the confidence.

## Output

Return only valid JSON:

```json
{
  "technical_category": "cloud_computing",
  "confidence": 0.0,
  "evidence": "short evidence phrase under 30 words"
}
```

`confidence` must be between 0 and 1.
