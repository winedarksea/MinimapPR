use super::*;

#[test]
fn lenient_reads_match_routing_py() {
    let document = parse_classifier_routing_document(
        r#"{
            "classifiers": {
                " yamnet ": {"backend": " YAMNet ", "min_confidence": null},
                "drone_head": {"backend": "drone_head", "preprocess_profile": "  "}
            },
            "contexts": {"localized_render": {"run": ["yamnet"]}},
            "chains": [{"id": "drone_head", "after": "yamnet", "input": "Embedding",
                        "trigger_labels": " Engine ", "score_weight": 0}],
            "triggers": null
        }"#,
    )
    .unwrap();
    assert_eq!(document.version, 1);
    let yamnet = &document.classifiers["yamnet"];
    assert_eq!((yamnet.backend.as_str(), yamnet.min_confidence), ("yamnet", 0.0));
    assert_eq!(document.classifiers["drone_head"].preprocess_profile, None);
    let chain = &document.chains[0];
    assert_eq!(chain.input, "embedding");
    assert_eq!(chain.trigger_labels.iter().collect::<Vec<_>>(), ["engine"]);
    // routing.py `float(x or 1.0)` turns an explicit 0 into 1.0.
    assert_eq!(chain.score_weight, 1.0);
    assert!(document.triggers.is_empty());
}

#[test]
fn serialized_documents_parse_back_identically() {
    let chain = FieldPhoneClassifierChain::default_chain();
    let reparsed = parse_classifier_routing_document(&chain.to_json()).unwrap();
    assert_eq!(&reparsed, chain.document());
}
