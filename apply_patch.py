"""Apply the small edits to existing files. Run from the project root:

    python apply_patch.py

All anchors are checked first. If any file is missing or any anchor does not
match exactly once, nothing is written. Commit or back up first.
"""
import sys
from pathlib import Path

E = {}

E["audiocodec/models/neural/codec.py"] = [
('        cfg["codebook_size"],\n    ).to(device)',
 '        cfg["codebook_size"],\n        vq_dim=cfg.get("vq_dim"),\n    ).to(device)'),
('            model.decoder(model.quantizer.decode_indices(idx))',
 '            model.decode_latent(model.quantizer.decode_indices(idx))'),
('outs.append(model.decoder(z)[:, 0, :].cpu().numpy())',
 'outs.append(model.decode_latent(z)[:, 0, :].cpu().numpy())'),
]

E["scripts/test_unquantized.py"] = [
('outs.append(model.decoder(model.encoder(segment))[0, 0].cpu().numpy())',
 'outs.append(\n            model.decode_latent(model.encode_latent(segment))[0, 0].cpu().numpy()\n        )'),
]

E["scripts/diagnose_codec.py"] = [
('        codebook_size=cfg.get("codebook_size", 128),\n    ).to(device)',
 '        codebook_size=cfg.get("codebook_size", 128),\n        vq_dim=cfg.get("vq_dim"),\n    ).to(device)'),
('    args = parser.parse_args()',
 '    parser.add_argument(\n        "--full",\n        action="store_true",\n        help="Use the whole utterance instead of a --seconds crop from the middle."\n    )\n\n    args = parser.parse_args()'),
('            if audio.numel() < length:\n'
 '                audio = torch.nn.functional.pad(\n'
 '                    audio,\n'
 '                    (0, length - audio.numel())\n'
 '                )\n'
 '            else:\n'
 '                audio = audio[:length]',
 '            if args.full:\n'
 '                factor = 2 ** len(cfg.get("channels", (64, 128, 256, 256)))\n'
 '                target = audio.numel() + (-audio.numel()) % factor\n'
 '            else:\n'
 '                target = length\n'
 '\n'
 '            if audio.numel() < target:\n'
 '                audio = torch.nn.functional.pad(\n'
 '                    audio,\n'
 '                    (0, target - audio.numel())\n'
 '                )\n'
 '            elif audio.numel() > target:\n'
 '                start = (audio.numel() - target) // 2\n'
 '                audio = audio[start:start + target]'),
('z = model.encoder(x)', 'z = model.encode_latent(x)'),
('direct = model.decoder(z)[..., :x.shape[-1]]',
 'direct = model.decode_latent(z)[..., :x.shape[-1]]'),
('quantized = model.decoder(q)[..., :x.shape[-1]]',
 'quantized = model.decode_latent(q)[..., :x.shape[-1]]'),
]

E["scripts/inspect_latents.py"] = [
('def main():',
 'def resolve_dataset_root(root):\n'
 '    """Same dataset-root logic as train.py."""\n'
 '    if (root / "LibriSpeech" / "dev-clean").exists():\n'
 '        return root / "LibriSpeech" / "dev-clean"\n'
 '    if (root / "dev-clean").exists():\n'
 '        return root / "dev-clean"\n'
 '    return root\n'
 '\n\n'
 'def main():'),
('dataset_root = PROJECT_ROOT / "data"',
 'dataset_root = resolve_dataset_root(PROJECT_ROOT / "data" / "training")'),
('        codebook_size=config["codebook_size"]\n    ).to(device)',
 '        codebook_size=config["codebook_size"],\n'
 '        vq_dim=checkpoint.get("config", config).get("vq_dim")\n    ).to(device)'),
('strict=False', 'strict=True'),
('        paths=val_paths,\n        random_crop=False\n    )',
 '        paths=val_paths,\n        random_crop=False,\n        eval_crops=4\n    )'),
('z = model.encoder(batch)', 'z = model.encode_latent(batch)'),
]

E["scripts/train.py"] = [
('    parser.add_argument("--progress-every", type=int, default=25)',
 '    parser.add_argument(\n'
 '        "--tag",\n'
 '        default=None,\n'
 '        help="Suffix for checkpoint files: best_<tag>.pt, latest_<tag>.pt. "\n'
 '             "Defaults to \'unquantized\' with --disable-quantizer."\n'
 '    )\n\n'
 '    parser.add_argument(\n'
 '        "--val-crops",\n'
 '        type=int,\n'
 '        default=4,\n'
 '        help="Evenly spaced validation crops per file (not just the first segment)."\n'
 '    )\n\n'
 '    parser.add_argument("--progress-every", type=int, default=25)'),
('    config_path = PROJECT_ROOT / "configs" / "base.json"',
 '    tag = args.tag or ("unquantized" if args.disable_quantizer else "")\n'
 '    suffix = f"_{tag}" if tag else ""\n\n'
 '    config_path = PROJECT_ROOT / "configs" / "base.json"'),
('        paths=val_paths,\n        random_crop=False\n    )',
 '        paths=val_paths,\n        random_crop=False,\n        eval_crops=args.val_crops\n    )'),
('        codebook_size=cfg["codebook_size"]\n    ).to(device)',
 '        codebook_size=cfg["codebook_size"],\n        vq_dim=cfg.get("vq_dim")\n    ).to(device)'),
('    checkpoint_dir.mkdir(parents=True, exist_ok=True)',
 '    checkpoint_dir.mkdir(parents=True, exist_ok=True)\n\n'
 '    # Remember which speakers/files were held out, for export_heldout.py.\n'
 '    with open(checkpoint_dir / f"split{suffix}.json", "w", encoding="utf-8") as f:\n'
 '        json.dump(\n'
 '            {\n'
 '                "dataset_root": str(dataset_root),\n'
 '                "val_speakers": sorted(val_speakers),\n'
 '                "val_paths": [str(p) for p in val_paths],\n'
 '            },\n'
 '            f,\n'
 '            indent=2\n'
 '        )'),
('latents = model.encoder(batch)', 'latents = model.encode_latent(batch)'),
('"commitment": torch.zeros((), device=device)',
 '"commitment": torch.zeros((), device=device),\n            "mel": torch.zeros((), device=device)'),
('\n                commitment_weight=cfg["commitment_weight"]\n',
 '\n                commitment_weight=cfg["commitment_weight"],\n'
 '                mel_weight=cfg.get("mel_loss_weight", 0.0),\n'
 '                sample_rate=sample_rate\n'),
('\n                    commitment_weight=cfg["commitment_weight"]\n',
 '\n                    commitment_weight=cfg["commitment_weight"],\n'
 '                    mel_weight=cfg.get("mel_loss_weight", 0.0),\n'
 '                    sample_rate=sample_rate\n'),
("                    f\"Commitment: {loss_parts['commitment'].item():.4f}\",",
 "                    f\"Commitment: {loss_parts['commitment'].item():.4f} | \"\n"
 "                    f\"Mel: {loss_parts['mel'].item():.4f}\","),
('latest_path = checkpoint_dir / "latest.pt"',
 'latest_path = checkpoint_dir / f"latest{suffix}.pt"'),
('temp_path = checkpoint_dir / "latest.tmp"',
 'temp_path = checkpoint_dir / f"latest{suffix}.tmp"'),
('torch.save(checkpoint, checkpoint_dir / "best.pt")',
 'torch.save(checkpoint, checkpoint_dir / f"best{suffix}.pt")'),
]


def main():
    root = Path.cwd()
    new_text = {}
    problems = []

    for rel, edits in E.items():
        path = root / rel

        if not path.exists():
            problems.append(f"{rel}: file not found (run from the project root)")
            continue

        text = path.read_text(encoding="utf-8")

        for n, (old, new) in enumerate(edits, 1):
            count = text.count(old)

            if count != 1:
                problems.append(
                    f"{rel}: edit {n} matched {count} times: {old[:60]!r}"
                )
            else:
                text = text.replace(old, new)

        new_text[rel] = text

    if problems:
        print("Nothing written. Problems:")
        for p in problems:
            print("  " + p)
        sys.exit(1)

    for rel, text in new_text.items():
        (root / rel).write_text(text, encoding="utf-8")
        print(f"patched {rel} ({len(E[rel])} edits)")


if __name__ == "__main__":
    main()
