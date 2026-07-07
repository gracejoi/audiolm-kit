import numpy as np

from audiolm.cli import main


def test_info_runs(capsys):
    code = main(["info"])
    out = capsys.readouterr().out
    assert code == 0
    assert "audiolm-kit" in out
    assert "tokenize" in out


def test_no_command_prints_info(capsys):
    assert main([]) == 0
    assert "pipeline" in capsys.readouterr().out


def test_tokenize_detokenize_train_generate_roundtrip(tmp_path, capsys):
    # Build a small mono WAV.
    from audiolm.io.wav import write_wav

    sr = 8000
    t = np.arange(sr) / sr
    audio = 0.4 * np.sin(2 * np.pi * 200 * t)
    wav = str(tmp_path / "a.wav")
    write_wav(wav, audio, sr)

    codes = str(tmp_path / "c.npz")
    tok = str(tmp_path / "t.npz")
    assert (
        main(
            [
                "tokenize",
                wav,
                "--codes",
                codes,
                "--tokenizer",
                tok,
                "--quantizers",
                "4",
                "--codebook-size",
                "32",
            ]
        )
        == 0
    )

    recon = str(tmp_path / "r.wav")
    assert (
        main(["detokenize", codes, "--tokenizer", tok, "--output", recon, "--quantizers", "2"]) == 0
    )

    model = str(tmp_path / "m.npz")
    assert (
        main(
            [
                "train",
                codes,
                "--out",
                model,
                "--epochs",
                "1",
                "--d-model",
                "16",
                "--layers",
                "1",
                "--block-size",
                "8",
            ]
        )
        == 0
    )

    capsys.readouterr()  # clear
    assert main(["generate", model, "--tokens", "5", "--top-k", "10"]) == 0
    generated = capsys.readouterr().out.split()
    assert len(generated) == 6  # prompt token + 5 new
