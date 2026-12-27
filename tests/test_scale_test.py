from calico_align.llamacpp.scale_test import first_token


def test_first_token_parses_logprobs():
    result = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "token": "Blue",
                            "logprob": -0.5,
                            "top_logprobs": [
                                {"token": "Blue", "logprob": -0.5},
                                {"token": "The", "logprob": -1.0},
                            ],
                        }
                    ]
                }
            }
        ]
    }

    token, logprob, tops = first_token(result)

    assert token == "Blue"
    assert logprob == -0.5
    assert tops == [("Blue", -0.5), ("The", -1.0)]


def test_first_token_handles_missing_logprobs():
    assert first_token({}) == (None, None, [])
