# H2 Motivation Classification Prompt

You are coding why a company initiated or maintained an open-source software project for an empirical software engineering study.

## Task

Assign each project to one top-level motivation category and one fine-grained subcategory. Use only the supplied project metadata and coding notes. Do not use project survival status, later activity, popularity, or outside knowledge unless it is explicitly included in the input record.

## Top-Level Categories and Subcategories

### Economic

- `E1_more_effective_marketing`: the project demonstrates products, showcases capabilities, provides samples, or increases product visibility.
- `E2_benefiting_from_oss_based_business`: the project directly supports a commercial product, cloud service, enterprise distribution, SDK, API, or paid support model.
- `E3_customer_acquisition`: the project lowers migration, onboarding, or integration costs in a way that can convert users into customers.
- `E4_cost_reduction`: the project reduces development, maintenance, support, infrastructure, or delivery costs.
- `E5_market_access`: the project helps the company enter, preserve, or expand access to a hardware, platform, geographic, or ecosystem market.

### Technological

- `T1_higher_quality_and_availability`: the project improves quality, reliability, security, testing, diagnostics, performance, or availability.
- `T2_better_access_to_requirement`: the project opens a channel for requirements, feedback, validation, or user/developer needs.
- `T3_driving_innovation`: the project provides reusable libraries, frameworks, tools, research implementations, or engineering components that advance technical capability.

### Social

- `S1_building_credibility_and_trust`: the project builds trust through openness, transparency, identity, security assurance, compliance, or public accountability.
- `S2_larger_labor_pool`: the project supports education, training, developer learning, or expansion of the available talent pool.
- `S3_improving_reputation`: the project improves technical reputation, community standing, public image, or brand credibility.
- `S4_promoting_standardization`: the project promotes a platform, API, language, framework, interface, standard, or de facto ecosystem convention.

## Decision Rules

- Choose the dominant motivation visible from the supplied evidence.
- Economic motivation requires a direct business, product, service, customer, market, or cost link.
- Technological motivation focuses on engineering capability or innovation when direct business evidence is weaker.
- Social motivation focuses on ecosystem, reputation, trust, standardization, or talent-building outcomes.
- If several motivations are plausible, choose the one most directly supported by repository evidence and lower the confidence.

## Output

Return only valid JSON:

```json
{
  "motivation_category": "economic",
  "motivation_subcategory_code": "E2",
  "motivation_subcategory": "benefiting_from_oss_based_business",
  "confidence": 0.0,
  "evidence": "short evidence phrase under 30 words"
}
```

`confidence` must be between 0 and 1.
