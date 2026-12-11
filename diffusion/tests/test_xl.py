"""Label-table surgery, adapters and guidance on a tiny DiTRotary (no checkpoint needed)."""
import pytest
import torch

from diffusion import upstream
from diffusion import xl


def tiny_builder(num_classes: int):
    return upstream.dit_module().DiTRotary(input_size=(128, 16), patch_size=8, in_channels=4, hidden_size=64, depth=2,
                                          num_heads=4, mlp_ratio=2.0, num_classes=num_classes,
                                          class_dropout_prob=0.1, learn_sigma=False)


@pytest.fixture(scope="module")
def pretrained_state():
    torch.manual_seed(0)
    net = tiny_builder(3)
    # make every parameter non-trivial (upstream zero-inits the output and adaLN layers)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return {k: v.clone() for k, v in net.state_dict().items()}


def inputs(B=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, 4, 128, 16, generator=g), torch.randint(0, 1000, (B,), generator=g)


def test_table_layout_and_null_last(pretrained_state):
    old = pretrained_state[xl.TABLE_KEY]
    new = xl.extend_label_table(old)
    assert new.shape == (7, old.shape[1])
    assert torch.equal(new[:3], old[:3])
    for r in xl.COMPOSER_LABELS:
        assert torch.equal(new[r], old[0])
    assert torch.equal(new[xl.NULL], old[3])
    net = xl.composer_model(pretrained_state, tiny_builder)
    dropped = net.y_embedder.token_drop(torch.tensor([3, 4]), force_drop_ids=torch.tensor([1, 1]))
    assert dropped.tolist() == [xl.NULL, xl.NULL]


@pytest.mark.parametrize("method", xl.METHODS)
def test_identity_at_init(pretrained_state, method):
    """Before training, every composer label reproduces the pretrained Maestro output exactly."""
    ref = tiny_builder(3)
    ref.load_state_dict(pretrained_state)
    ref.eval()
    net = xl.composer_model(pretrained_state, tiny_builder)
    xl.prepare(net, method)
    z, t = inputs()
    with torch.no_grad():
        e_ref = ref(z, t, torch.zeros(4, dtype=torch.long))
        e_null_ref = ref(z, t, torch.full((4,), 3, dtype=torch.long))
        for lab in (xl.MAESTRO, *xl.COMPOSER_LABELS):
            assert torch.allclose(net(z, t, torch.full((4,), lab, dtype=torch.long)), e_ref, atol=1e-6)
        assert torch.allclose(net(z, t, torch.full((4,), xl.NULL, dtype=torch.long)), e_null_ref, atol=1e-6)


@pytest.mark.parametrize("method", xl.METHODS)
def test_only_intended_parameters_change(pretrained_state, method):
    net = xl.composer_model(pretrained_state, tiny_builder)
    groups = xl.prepare(net, method)
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    opt = torch.optim.AdamW([{"params": groups["rows"]}, {"params": groups["shared"]}], lr=1e-2, weight_decay=0.0)
    z, t = inputs(6)
    y = torch.tensor([3, 4, 5, 0, 1, xl.NULL])
    for _ in range(2):
        loss = net(z, t, y).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    table0, table1 = before[xl.TABLE_KEY], net.y_embedder.embedding_table.weight.detach()
    assert not torch.equal(table0[3:6], table1[3:6])
    assert torch.equal(table0[[0, 1, 2, 6]], table1[[0, 1, 2, 6]])  # Maestro/Muscore/Pop/null frozen
    trainable = set(xl.trainable_names(net))
    for n, p in net.named_parameters():
        if n not in trainable:
            assert torch.equal(before[n], p.detach()), n
    if method == "rows":
        assert trainable == {xl.TABLE_KEY}
    else:
        assert any(n != xl.TABLE_KEY and not torch.equal(before[n], dict(net.named_parameters())[n].detach())
                   for n in trainable)


def test_load_finetuned_round_trip(pretrained_state):
    net = xl.composer_model(pretrained_state, tiny_builder)
    xl.prepare(net, "difffit")
    with torch.no_grad():
        for n, p in net.named_parameters():
            if p.requires_grad:
                p.add_(0.01)
    saved = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}
    orig = xl.composer_model
    try:
        xl.composer_model = lambda state=None: orig(pretrained_state, tiny_builder)
        net2 = xl.load_finetuned("difffit", saved)
    finally:
        xl.composer_model = orig
    z, t = inputs()
    y = torch.tensor([3, 4, 5, 0])
    with torch.no_grad():
        assert torch.allclose(net.eval()(z, t, y), net2(z, t, y), atol=1e-6)


def test_guidance_w1_is_conditional_and_formula(pretrained_state):
    net = xl.composer_model(pretrained_state, tiny_builder)
    with torch.no_grad():
        net.y_embedder.embedding_table.weight[3] += 0.3  # make Schubert differ from Maestro
    z, t = inputs()
    y = torch.full((4,), xl.SCHUBERT, dtype=torch.long)
    with torch.no_grad():
        e_c, e_m = net(z, t, y), net(z, t, torch.zeros_like(y))
        assert torch.equal(xl.GuidedEps(net, 1.0)(z, t, y), e_c)
        g = xl.GuidedEps(net, 3.0)(z, t, y)
        assert torch.allclose(g, e_m + 3.0 * (e_c - e_m), atol=1e-5)


def test_routed_adapter_only_affects_its_composer(pretrained_state):
    """Changing the Schubert adapter changes Schubert-labelled outputs only."""
    net = xl.composer_model(pretrained_state, tiny_builder)
    xl.prepare(net, "routed", rank=4)
    z, t = inputs()
    labels = {lab: torch.full((4,), lab, dtype=torch.long) for lab in (xl.MAESTRO, *xl.COMPOSER_LABELS)}
    with torch.no_grad():
        before = {lab: net(z, t, y) for lab, y in labels.items()}
        for m in net.modules():
            if isinstance(m, xl.RoutedLoRALinear):
                m.B[0].normal_()  # route 0 = Schubert
        after = {lab: net(z, t, y) for lab, y in labels.items()}
    assert not torch.allclose(after[xl.SCHUBERT], before[xl.SCHUBERT])
    for lab in (xl.MAESTRO, xl.BEETHOVEN, xl.CHOPIN):
        assert torch.equal(after[lab], before[lab])
