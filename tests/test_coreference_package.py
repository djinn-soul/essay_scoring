"""Tests for the packaged coreference module."""

import pytest

import essay_scoring.coreference as coref_package
import essay_scoring.coreference.example as coref_example
import essay_scoring.coreference.features as coref_features
import essay_scoring.coreference.pronouns as coref_pronouns
import essay_scoring.coreference.proper_nouns as coref_proper
import essay_scoring.coreference.resolver as coref_resolver
import essay_scoring.coreference.resources as coref_resources
import essay_scoring.coreference.syntax as coref_syntax
from tests.coreference_fakes import FakeDoc, FakeMorph, FakeSentence, FakeToken


def test_coreference_exports_and_resources(monkeypatch) -> None:
    """The package exports and resource loader should resolve correctly."""

    assert coref_package.rule_based_coref_resolution_v4 is coref_resolver.rule_based_coref_resolution_v4
    assert coref_package.get_gender is coref_features.get_gender
    assert coref_package.find_subject is coref_syntax.find_subject
    assert not hasattr(coref_package, "_resolve_pronoun")
    assert not hasattr(coref_package, "_resolve_proper_noun")

    monkeypatch.setattr(coref_resources, "nlp", None)
    with pytest.raises(RuntimeError):
        coref_resources.get_coreference_nlp()

    fake_nlp = lambda text: text
    monkeypatch.setattr(coref_resources, "nlp", fake_nlp)
    assert coref_resources.get_coreference_nlp() is fake_nlp


def test_gender_number_and_agreement_paths(monkeypatch) -> None:
    """Gender, number, and agreement helpers should cover all branches."""

    pronoun = FakeToken(text="he", lemma_="he", pos_="PRON", tag_="PRP")
    morph_token = FakeToken(text="Alex", lemma_="alex", pos_="PROPN", tag_="NNP", morph=FakeMorph({"Gender": ["Masc"]}))
    named_person = FakeToken(text="Mary", lemma_="mary", pos_="PROPN", tag_="NNP", ent_type_="PERSON")
    guessed_person = FakeToken(text="Jordan", lemma_="jordan", pos_="PROPN", tag_="NNP", ent_type_="PERSON")
    female_guess = FakeToken(text="Erica", lemma_="erica", pos_="PROPN", tag_="NNP", ent_type_="PERSON")
    neuter_noun = FakeToken(text="report", lemma_="report", pos_="NOUN", tag_="NN")
    default_token = FakeToken(text="idea", lemma_="idea", pos_="NOUN", tag_="NN")

    monkeypatch.setattr(coref_resources.DETECTOR, "get_gender", lambda text: "mostly_male")
    assert coref_features.get_gender(pronoun) == "Masc"
    assert coref_features.get_gender(morph_token) == "Masc"
    assert coref_features.get_gender(named_person) == "Fem"
    assert coref_features.get_gender(guessed_person) == "Masc"

    monkeypatch.setattr(coref_resources.DETECTOR, "get_gender", lambda text: "unknown")
    assert coref_features.get_gender(guessed_person) == "Unspecified"
    monkeypatch.setattr(coref_resources.DETECTOR, "get_gender", lambda text: "female")
    assert coref_features.get_gender(female_guess) == "Fem"
    assert coref_features.get_gender(neuter_noun) == "Neut"
    assert coref_features.get_gender(default_token) == "Unspecified"

    pronoun_plural = FakeToken(text="they", lemma_="they", pos_="PRON", tag_="PRP")
    morph_number = FakeToken(text="dogs", lemma_="dog", pos_="NOUN", tag_="NNS", morph=FakeMorph({"Number": ["Plur"]}))
    singular_tag = FakeToken(text="book", lemma_="book", pos_="NOUN", tag_="NN")
    plural_tag = FakeToken(text="cars", lemma_="car", pos_="NOUN", tag_="NNS")
    default_number = FakeToken(text="thing", lemma_="thing", pos_="X", tag_="FW")
    assert coref_features.get_number(pronoun_plural) == ["Plur"]
    assert coref_features.get_number(morph_number) == ["Plur"]
    assert coref_features.get_number(singular_tag) == ["Sing"]
    assert coref_features.get_number(plural_tag) == ["Plur"]
    assert coref_features.get_number(default_number) == ["Sing"]

    fem_pronoun = FakeToken(text="she", lemma_="she", pos_="PRON", tag_="PRP")
    male_candidate = FakeToken(text="John", lemma_="john", pos_="PROPN", tag_="NNP", ent_type_="PERSON")
    assert coref_features.check_agreement(fem_pronoun, male_candidate) == (False, False)
    assert coref_features.check_agreement(FakeToken(text="it", lemma_="it", pos_="PRON", tag_="PRP"), neuter_noun) == (True, False)
    assert coref_features.check_agreement(FakeToken(text="it", lemma_="it", pos_="PRON", tag_="PRP"), named_person) == (False, False)
    singular_they_candidate = FakeToken(text="friend", lemma_="friend", pos_="NOUN", tag_="NN")
    assert coref_features.check_agreement(pronoun_plural, singular_they_candidate) == (True, True)
    collective_candidate = FakeToken(text="team", lemma_="team", pos_="NOUN", tag_="NN")
    assert coref_features.check_agreement(FakeToken(text="we", lemma_="we", pos_="PRON", tag_="PRP"), collective_candidate) == (True, False)
    assert coref_features.check_agreement(FakeToken(text="we", lemma_="we", pos_="PRON", tag_="PRP"), singular_tag) == (False, False)
    assert coref_features.is_reflexive(FakeToken(text="himself", lemma_="himself", pos_="PRON", tag_="PRP")) is True
    assert coref_features.is_reflexive(FakeToken(text="him", lemma_="him", pos_="PRON", tag_="PRP")) is False


def test_syntax_helpers(monkeypatch) -> None:
    """Syntax helpers should cover subject, speaker, and pleonastic-it checks."""

    subject = FakeToken(text="manager", lemma_="manager", pos_="NOUN", tag_="NN", dep_="nsubj")
    verb = FakeToken(text="said", lemma_="say", pos_="VERB", tag_="VBD", dep_="ROOT")
    object_token = FakeToken(text="himself", lemma_="himself", pos_="PRON", tag_="PRP", dep_="dobj", head=verb)
    verb.children = [subject]
    assert coref_syntax.find_subject(object_token) is subject

    non_person_subject = FakeToken(text="team", lemma_="team", pos_="NOUN", tag_="NN", dep_="nsubj")
    hidden_person = FakeToken(text="Alice", lemma_="alice", pos_="PROPN", tag_="NNP", dep_="compound", ent_type_="PERSON", i=-1)
    non_person_subject.subtree = [hidden_person, non_person_subject]
    verb.children = [non_person_subject]
    assert coref_syntax.find_subject(object_token) is hidden_person
    attached = FakeToken(text="carefully", lemma_="carefully", pos_="ADV", tag_="RB", dep_="advmod", head=object_token)
    assert coref_syntax.find_subject(attached) is hidden_person
    lonely = FakeToken(text="detour", lemma_="detour", pos_="ADP", tag_="IN", dep_="prep")
    assert coref_syntax.find_subject(lonely) is None
    subjectless_verb = FakeToken(text="arrived", lemma_="arrive", pos_="VERB", tag_="VBD", dep_="ROOT", children=[])
    dependent = FakeToken(text="there", lemma_="there", pos_="ADV", tag_="RB", dep_="advmod", head=subjectless_verb)
    assert coref_syntax.find_subject(dependent) is None

    quoted_pronoun = FakeToken(text="I", lemma_="i", pos_="PRON", tag_="PRP", dep_="dobj")
    quoted_pronoun.sent = FakeSentence(0, 3)
    quoted_pronoun.head = verb
    verb.children = [subject]
    verb.sent = quoted_pronoun.sent
    assert coref_syntax.find_speaker(quoted_pronoun) is subject

    nested_pronoun = FakeToken(text="we", lemma_="we", pos_="PRON", tag_="PRP", dep_="nsubj")
    ccomp = FakeToken(text="finish", lemma_="finish", pos_="VERB", tag_="VB", dep_="ccomp", head=verb)
    nested_pronoun.head = ccomp
    nested_pronoun.sent = FakeSentence(0, 4)
    ccomp.sent = nested_pronoun.sent
    verb.sent = nested_pronoun.sent
    verb.children = [subject]
    assert coref_syntax.find_speaker(nested_pronoun) is subject
    drifting_pronoun = FakeToken(text="we", lemma_="we", pos_="PRON", tag_="PRP", dep_="pobj")
    bridge = FakeToken(text="after", lemma_="after", pos_="ADP", tag_="IN", dep_="prep", head=verb)
    drifting_pronoun.head = bridge
    drifting_pronoun.sent = nested_pronoun.sent
    bridge.sent = nested_pronoun.sent
    assert coref_syntax.find_speaker(drifting_pronoun) is None

    plain_pronoun = FakeToken(text="they", lemma_="they", pos_="PRON", tag_="PRP")
    assert coref_syntax.find_speaker(plain_pronoun) is None

    weather_verb = FakeToken(text="rains", lemma_="rain", pos_="VERB", tag_="VB")
    time_attr = FakeToken(text="noon", lemma_="noon", pos_="NOUN", tag_="NN", dep_="attr", ent_type_="TIME")
    time_attr.children = []
    time_attr.subtree = [time_attr]
    be_verb = FakeToken(text="is", lemma_="be", pos_="AUX", tag_="VB")
    be_verb.children = [time_attr]
    cleft_attr = FakeToken(text="Susan", lemma_="susan", pos_="PROPN", tag_="NNP", dep_="attr")
    relcl = FakeToken(text="who", lemma_="who", pos_="PRON", tag_="WP", dep_="relcl", head=cleft_attr)
    be_verb.children = [cleft_attr, relcl]
    assert coref_syntax._check_weather_verbs(weather_verb) is True
    assert coref_syntax._check_weather_verbs(be_verb) is False
    assert coref_syntax._check_time_attributes(FakeToken(text="looks", lemma_="look", pos_="VERB", tag_="VB")) is False
    be_with_time = FakeToken(text="is", lemma_="be", pos_="AUX", tag_="VB", children=[time_attr])
    assert coref_syntax._check_time_attributes(be_with_time) is True
    no_attr_be = FakeToken(text="is", lemma_="be", pos_="AUX", tag_="VB", children=[])
    assert coref_syntax._check_time_attributes(no_attr_be) is False
    clausal = FakeToken(text="seems", lemma_="seem", pos_="VERB", tag_="VB", children=[FakeToken(text="done", lemma_="do", pos_="VERB", tag_="VB", dep_="ccomp")])
    assert coref_syntax._check_clausal_complements(clausal) is True
    assert coref_syntax._check_clausal_complements(weather_verb) is False
    relcl.sent = FakeSentence(0, 3)
    be_verb.sent = relcl.sent
    assert coref_syntax._check_cleft_construction(be_verb) is True
    relcl.sent = FakeSentence(10, 12)
    assert coref_syntax._check_cleft_construction(be_verb) is False

    pleonastic = FakeToken(text="It", lemma_="it", pos_="PRON", tag_="PRP", dep_="expl")
    assert coref_syntax.is_pleonastic_it(pleonastic) is True
    subject_it = FakeToken(text="It", lemma_="it", pos_="PRON", tag_="PRP", dep_="nsubj", head=weather_verb)
    assert coref_syntax.is_pleonastic_it(subject_it) is True
    subject_it.head = be_with_time
    assert coref_syntax.is_pleonastic_it(subject_it) is True
    subject_it.head = FakeToken(text="runs", lemma_="run", pos_="VERB", tag_="VB")
    assert coref_syntax.is_pleonastic_it(subject_it) is False
    object_it = FakeToken(text="it", lemma_="it", pos_="PRON", tag_="PRP", dep_="dobj", head=weather_verb)
    assert coref_syntax.is_pleonastic_it(object_it) is False
    assert coref_syntax.is_pleonastic_it(FakeToken(text="He", lemma_="he", pos_="PRON", tag_="PRP")) is False


def test_pronoun_and_proper_noun_resolution(monkeypatch) -> None:
    """Resolution helpers should cover their public decision branches."""

    non_pronoun = FakeToken(text="house", lemma_="house", pos_="NOUN", tag_="NN", i=0)
    doc = FakeDoc([non_pronoun], [FakeSentence(0, 1)])
    assert coref_pronouns._resolve_pronoun(non_pronoun, doc, options={}) == (None, 0.0, "N/A")

    pleonastic = FakeToken(text="it", lemma_="it", pos_="PRON", tag_="PRP", i=0)
    doc = FakeDoc([pleonastic], [FakeSentence(0, 1)])
    processed_mentions: set[int] = set()
    monkeypatch.setattr(coref_pronouns, "is_pleonastic_it", lambda token: True)
    assert coref_pronouns._resolve_pronoun(pleonastic, doc, options={"processed_mentions": processed_mentions}) == (None, 0.0, "N/A")
    assert pleonastic.i in processed_mentions

    reflexive = FakeToken(text="himself", lemma_="himself", pos_="PRON", tag_="PRP", i=1)
    subject = FakeToken(text="John", lemma_="john", pos_="PROPN", tag_="NNP", ent_type_="PERSON", i=0)
    doc = FakeDoc([subject, reflexive], [FakeSentence(0, 2)])
    monkeypatch.setattr(coref_pronouns, "is_pleonastic_it", lambda token: False)
    monkeypatch.setattr(coref_pronouns, "find_subject", lambda token: subject)
    assert coref_pronouns._resolve_pronoun(reflexive, doc, options={}) == (subject, 0.95, "Reflexive Pronoun -> Subject")

    relative_head = FakeToken(text="man", lemma_="man", pos_="NOUN", tag_="NN", i=0)
    relative = FakeToken(text="who", lemma_="who", pos_="PRON", tag_="WP", i=1, head=relative_head)
    doc = FakeDoc([relative_head, relative], [FakeSentence(0, 2)])
    monkeypatch.setattr(coref_pronouns, "check_agreement", lambda pronoun, candidate: (True, False))
    assert coref_pronouns._resolve_pronoun(relative, doc, options={}) == (relative_head, 0.92, "Relative Pronoun -> Syntactic Head")

    quoted = FakeToken(text="I", lemma_="i", pos_="PRON", tag_="PRP", i=1)
    speaker = FakeToken(text="Mary", lemma_="mary", pos_="PROPN", tag_="NNP", ent_type_="PERSON", i=0)
    doc = FakeDoc([speaker, quoted], [FakeSentence(0, 2)])
    monkeypatch.setattr(coref_pronouns, "find_speaker", lambda token: speaker)
    assert coref_pronouns._resolve_pronoun(quoted, doc, options={}) == (speaker, 0.90, "Quoted Pronoun -> Speaker")

    candidate = FakeToken(text="John", lemma_="john", pos_="PROPN", tag_="NNP", ent_type_="PERSON", dep_="nsubj", i=0)
    possessive = FakeToken(text="his", lemma_="his", pos_="PRON", tag_="PRP$", i=1)
    doc = FakeDoc([candidate, possessive], [FakeSentence(0, 2)])
    monkeypatch.setattr(coref_pronouns, "check_agreement", lambda pronoun, cand: (True, False))
    antecedent, confidence, rule = coref_pronouns._resolve_pronoun(possessive, doc, options={})
    assert antecedent is candidate and confidence > 0.0 and rule == "Possessive Antecedent"

    personal_candidate = FakeToken(text="team", lemma_="team", pos_="NOUN", tag_="NN", ent_type_="ORG", dep_="nsubj", i=0)
    personal_candidate.similarity_value = 0.9
    personal = FakeToken(text="they", lemma_="they", pos_="PRON", tag_="PRP", i=1)
    doc = FakeDoc([personal_candidate, personal], [FakeSentence(0, 2)])
    monkeypatch.setattr(coref_pronouns, "check_agreement", lambda pronoun, cand: (True, True))
    antecedent, confidence, rule = coref_pronouns._resolve_pronoun(
        personal,
        doc,
        options={"similarity_threshold": 0.9, "use_similarity_fallback": True},
    )
    assert antecedent is personal_candidate and confidence > 0.0 and rule == "Std Pronoun: Agreement + Proximity"

    reject = FakeToken(text="tree", lemma_="tree", pos_="NOUN", tag_="NN", i=0)
    pronoun = FakeToken(text="she", lemma_="she", pos_="PRON", tag_="PRP", i=1)
    doc = FakeDoc([reject, pronoun], [FakeSentence(0, 2)])
    monkeypatch.setattr(coref_pronouns, "check_agreement", lambda pron, cand: (False, False))
    assert coref_pronouns._resolve_pronoun(pronoun, doc, options={}) == (None, 0.0, "N/A")

    bad_candidate = FakeToken(text="quickly", lemma_="quickly", pos_="ADV", tag_="RB", i=0)
    pronoun = FakeToken(text="they", lemma_="they", pos_="PRON", tag_="PRP", i=1)
    doc = FakeDoc([bad_candidate, pronoun], [FakeSentence(0, 2)])
    assert coref_pronouns._resolve_pronoun(pronoun, doc, options={}) == (None, 0.0, "N/A")

    prior_pronoun = FakeToken(text="he", lemma_="he", pos_="PRON", tag_="PRP", dep_="nsubj", i=0)
    later_pronoun = FakeToken(text="they", lemma_="they", pos_="PRON", tag_="PRP", i=1)
    later_pronoun.similarity_value = 0.95
    doc = FakeDoc([prior_pronoun, later_pronoun], [FakeSentence(0, 2)])
    monkeypatch.setattr(coref_pronouns, "check_agreement", lambda pron, cand: (True, False))
    antecedent, confidence, rule = coref_pronouns._resolve_pronoun(
        later_pronoun,
        doc,
        options={"similarity_threshold": 0.5, "use_similarity_fallback": True},
    )
    assert antecedent is prior_pronoun and confidence > 0.0 and rule == "Std Pronoun: Agreement + Proximity"

    exact = FakeToken(text="Smith", lemma_="smith", pos_="PROPN", tag_="NNP", ent_type_="PERSON", i=2)
    full_name = FakeToken(text="John Smith", lemma_="john smith", pos_="PROPN", tag_="NNP", ent_type_="PERSON", i=0)
    same_name = FakeToken(text="Smith", lemma_="smith", pos_="PROPN", tag_="NNP", ent_type_="PERSON", i=1)
    doc = FakeDoc([full_name, same_name, exact], [FakeSentence(0, 3)])
    antecedent, confidence, rule = coref_proper._resolve_proper_noun(exact, doc, 0, set())
    assert antecedent is full_name and confidence == 0.95 and rule == "ON Partial Match (Last Name)"
    assert coref_proper._resolve_proper_noun(exact, doc, 0, {full_name.i}) == (None, 0.0, "N/A")
    non_person = FakeToken(text="Acme", lemma_="acme", pos_="PROPN", tag_="NNP", ent_type_="ORG", i=0)
    later_name = FakeToken(text="Alice", lemma_="alice", pos_="PROPN", tag_="NNP", ent_type_="PERSON", i=1)
    assert coref_proper._resolve_proper_noun(later_name, FakeDoc([non_person, later_name], [FakeSentence(0, 2)]), 0, set()) == (
        None,
        0.0,
        "N/A",
    )
    no_match = FakeToken(text="Alice", lemma_="alice", pos_="PROPN", tag_="NNP", ent_type_="PERSON", i=0)
    assert coref_proper._resolve_proper_noun(no_match, FakeDoc([no_match], [FakeSentence(0, 1)]), 0, set()) == (None, 0.0, "N/A")


def test_resolver_and_example(monkeypatch, capsys) -> None:
    """The public resolver and example runner should serialize spans predictably."""

    pronoun = FakeToken(text="She", lemma_="she", pos_="PRON", tag_="PRP", i=1, idx=5)
    antecedent = FakeToken(text="Alice", lemma_="alice", pos_="PROPN", tag_="NNP", i=0, idx=0)
    proper = FakeToken(text="Smith", lemma_="smith", pos_="PROPN", tag_="NNP", i=2, idx=9)
    doc = FakeDoc([antecedent, pronoun, proper], [FakeSentence(0, 3)])
    monkeypatch.setattr(coref_resolver, "get_coreference_nlp", lambda: (lambda text: doc))
    monkeypatch.setattr(coref_resolver, "_resolve_pronoun", lambda token, doc, options: (antecedent, 0.91, "Pronoun Rule"))
    monkeypatch.setattr(coref_resolver, "_resolve_proper_noun", lambda token, doc, start, processed: (antecedent, 0.88, "Proper Rule"))
    resolved = coref_resolver.rule_based_coref_resolution_v4("Alice said she arrived.", search_sentences=2)
    assert resolved[0][0]["text"] == "She"
    assert resolved[0][1]["text"] == "Alice"
    assert resolved[0][3] == "Pronoun Rule"
    assert resolved[1][3] == "Proper Rule"

    skipped = FakeToken(text="She", lemma_="she", pos_="PRON", tag_="PRP", i=2, idx=12)
    processed_doc = FakeDoc([antecedent, pronoun, skipped], [FakeSentence(0, 3)])
    monkeypatch.setattr(coref_resolver, "get_coreference_nlp", lambda: (lambda text: processed_doc))
    def resolve_with_skip(token, doc, options):
        if token.i == 1:
            options["processed_mentions"].add(2)
        return antecedent, 0.91, "Pronoun Rule"

    monkeypatch.setattr(coref_resolver, "_resolve_pronoun", resolve_with_skip)
    assert coref_resolver.rule_based_coref_resolution_v4("Alice said she arrived.", search_sentences=2) == [
        ({"text": "She", "start": 5, "end": 8}, {"text": "Alice", "start": 0, "end": 5}, 0.91, "Pronoun Rule")
    ]

    monkeypatch.setattr(coref_example, "rule_based_coref_resolution_v4", lambda text, **kwargs: [({"text": text}, {"text": "ante"}, 0.5, "rule")])
    example_results = coref_example.run_coreference_example()
    assert set(example_results) == set(coref_example.SAMPLE_TEXTS)
    assert "completed" in capsys.readouterr().out
