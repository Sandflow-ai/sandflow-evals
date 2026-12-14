from sandflow_evals.models.hf import HEADER, prompt

# The prompt format of the dust-research-v1 model card.
SYSTEM = "<|im_start|>system\nYou are a Sandflow 3D model.<|im_end|>\n<|im_start|>user\n"
HEAD = '{"task":"generate","lang":"sand3d","version":"1.x.x","form":"parts","joints":false}\n\n'
VIEWS = "\n".join(["<|vision_start|><|image_pad|><|vision_end|>"] * 4)
OPEN = "<|im_end|>\n<|im_start|>assistant\n"


def test_prompts_match_model_card():
    text, _ = prompt("item", "A red chair.", [], HEADER)
    assert "".join(text) == SYSTEM + HEAD + "A red chair." + OPEN
    views, _ = prompt("item", None, list("abcd"), HEADER)
    assert "".join(views) == SYSTEM + HEAD + VIEWS + OPEN


def test_instruction_and_image_reach_the_same_user_turn():
    chunks, paths = prompt("item", "", ["sheet.png"], HEADER, image_instruction="X × Y × Z: 1 × 2 × 3 mm.")
    assert paths == ["sheet.png"]
    assert "".join(chunks) == SYSTEM + HEAD + VIEWS.splitlines()[0] + "\n\nX × Y × Z: 1 × 2 × 3 mm." + OPEN
