import numpy as np

from audiolm.data.dataset import TokenDataset
from audiolm.model.config import LMConfig
from audiolm.model.lm import AudioLM
from audiolm.train.trainer import TrainConfig, Trainer


def test_model_overfits_a_repeating_pattern():
    # A short periodic token stream should be easy to memorize; if autograd,
    # the optimizer, and the model are all wired correctly the loss must fall
    # well below its random-init value of log(vocab_size).
    pattern = np.tile([1, 2, 3, 4, 5, 6, 7], 40)
    dataset = TokenDataset(pattern, block_size=8)
    cfg = LMConfig(vocab_size=8, d_model=32, n_layers=2, n_heads=2, max_seq_len=16)
    model = AudioLM(cfg)

    trainer = Trainer(
        model, dataset, TrainConfig(lr=5e-3, batch_size=8, epochs=12, warmup_steps=5)
    )
    history = trainer.fit()

    assert history[-1] < history[0]
    # Random init sits around log(8) ~= 2.08; a memorized pattern goes lower.
    assert history[-1] < 1.0
