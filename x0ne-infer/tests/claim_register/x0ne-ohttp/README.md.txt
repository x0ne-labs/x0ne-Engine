== x0ne-ohttp/README.md
-- none key key+log: x0ne-ohttp/src: the client encapsulates to the key it pinned (its tests); no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
# x0ne-ohttp — prototype of the non-targeting layer Prototype. No x0ne binary uses it, no package ships it, and it changes nothing in what x0ne Engine guarantees today. It exists so that the design of a shared service can be measured before it is built: a client that encapsulates each request with Oblivious HTTP (RFC 9458) to a key it pinned beforehand, a relay that sees who asks but not what, a gateway that sees what is asked but not by whom, and a node set from which the client draws its server itself.

-- none key key+log: x0ne-ohttp/src: the client encapsulates to the key it pinned (its tests); no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
Prototype. No x0ne binary uses it, no package ships it, and it changes nothing in what x0ne Engine guarantees today. It exists so that the design of a shared service can be measured before it is built: a client that encapsulates each request with Oblivious HTTP (RFC 9458) to a key it pinned beforehand, a relay that sees who asks but not what, a gateway that sees what is asked but not by whom, and a node set from which the client draws its server itself.

-- none key key+log: the code it describes (x0ne-infer); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
## Topology client ──(message/ohttp-req)──> relay ──> gateway ──> target ^ │ │ (x0ne-infer, inside the TD) │ pins one key configuration │ └ one HPKE key per TD, generated there │ draws one node, uniformly └ forwards the body and nothing else; no retry └ never retries, never redraws

-- none key key+log: the code it describes (x0ne-infer); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
client ──(message/ohttp-req)──> relay ──> gateway ──> target ^ │ │ (x0ne-infer, inside the TD) │ pins one key configuration │ └ one HPKE key per TD, generated there │ draws one node, uniformly └ forwards the body and nothing else; no retry └ never retries, never redraws

-- none key key+log: the code it describes (x0ne-ohttp/README.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
Modules: config (pinned key configurations, application/ohttp-keys), message (Binary HTTP, RFC 9292, padded to power-of-two buckets; header fields with exact values, then the date to the minute), client, relay, gateway (replay cache bounded by the date window, one authority, listed paths), nodes (the published node set, its epoch, and the uniform draw).

-- none key key+log: x0ne-ohttp/src refuses a configuration without that suite (its tests); no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
Cryptography: the ohttp and bhttp crates (RFC 9458 and RFC 9292, by the RFC's author), HPKE from the hpke crate. KEMs offered: DHKEM(X25519, HKDF-SHA256) and X-Wing (ML-KEM-768 + X25519). One symmetric suite (HKDF-SHA256, AES-128-GCM): a configuration that does not offer it is refused, and the client uses it whatever else a configuration lists, so every client writes the same suite in the clear.

-- none key key+log: the tests of x0ne-ohttp it names; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Guarantee | Test | | Inside the encapsulation, the client stack sends no field that names the client: content-type and accept are application/json, authorization is one well-formed anonymous token (RFC 9577, type 0x0002), each once and in one order, then the date to the minute; the gateway refuses anything else | the_client_puts_no_identity_inside_the_encapsulation, an_authorization_value_that_is_not_a_token_never_leaves_the_client, free_form_accept_and_content_type_values_never_leave_the_client, the_gateway_refuses_any_field_a_hostile_client_could_name_itself_with |

-- none key key+log: the code it describes (x0ne-ohttp/README.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Guarantee | Test | | A key served to one user only is refused (Trail of Bits, TOB-WAPI-3) | a_key_served_to_one_user_only_is_refused, the_key_configuration_fetched_through_the_relay_must_match_the_pin |

-- none key key+log: the code it describes (x0ne-ohttp/README.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Guarantee | Test | | One suite for every client | a_configuration_without_aes_128_gcm_is_refused, the_client_encapsulates_with_aes_128_gcm_whatever_the_order_of_the_suites |

-- none key key+log: the code it describes (x0ne-ohttp/README.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Guarantee | Test | | A node set made for one user is refused; so is too small a set, or one of another epoch than the current one or the next | a_set_made_for_one_user_is_refused, a_set_too_small_to_hide_anyone_is_refused, a_set_of_a_retired_or_later_epoch_is_refused |

-- none key key+log: the tests of x0ne-ohttp it names; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Guarantee | Test | | Tampering, swapping or replaying by the relay is refused | a_byte_flipped_by_the_relay_in_the_request_is_refused_before_the_target, a_byte_flipped_by_the_relay_in_the_response_is_refused_by_the_client, the_answer_to_another_request_is_refused, a_request_replayed_by_the_relay_reaches_the_target_once, a_replay_is_refused_inside_the_window_and_after_it |

-- none key key+log: the tests of x0ne-ohttp it names; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Guarantee | Test | | Holding the public key is not enough to fill the replay cache: it takes only requests that passed every check, and forgets each one when its date leaves the window | requests_the_gateway_refuses_do_not_fill_the_replay_cache, a_full_replay_cache_empties_as_its_requests_leave_the_window, a_request_dated_outside_the_window_is_refused |

-- none key key+log: x0ne-ohttp gives the node set's digest to the client and logs it nowhere; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
- No transparency log: the node set's digest is given to the client, not proven included anywhere.

-- none key key+log: x0ne-ohttp/tests/nodes.rs: the three tests it names; rejects is the draw's rejection of a biased tail, not a pin; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Guarantee | Test | | The draw is the client's own and has no modulo bias; a node drawn 5 % more often than its share fails the chi-squared test | the_index_draw_rejects_the_biased_tail, the_draw_is_uniform_over_the_nodes, the_uniformity_test_sees_one_node_favoured_by_five_percent |
