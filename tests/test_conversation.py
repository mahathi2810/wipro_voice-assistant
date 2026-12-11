from vagent.pipeline.conversation import Conversation, user_message


def test_history_is_append_only_and_bounded():
    conv = Conversation("sys", history_tokens=200)
    for i in range(20):
        conv.add(f"question {i} " + "x" * 80, f"answer {i}")
    msgs = conv.messages("new")
    assert msgs[-1] == {"role": "user", "content": "new"}
    assert sum(len(m["content"]) for m in msgs) // 4 < 400
    assert "question 19" in msgs[-3]["content"]                       # the newest turns survive
    roles = [m["role"] for m in msgs]
    assert roles == ["user", "assistant"] * ((len(msgs) - 1) // 2) + ["user"]


def test_interrupted_turns_are_marked():
    conv = Conversation("sys")
    conv.add("tell me a story", "Once upon a time", interrupted=True)
    conv.add("hi", "", interrupted=True)
    assert conv.history[0].assistant == "Once upon a time —"
    assert conv.history[1].assistant == "(I was interrupted before answering.)"


def test_user_message_with_camera_log():
    msg = user_message("what is this?", "Camera log (newest last):\n- current view: a mug")
    assert msg.startswith("Camera log") and msg.endswith("User said: what is this?")
