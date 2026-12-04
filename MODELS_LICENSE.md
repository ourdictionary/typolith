# Typolith Model Weights License

Copyright (c) 2026 Aleksandr Masenkov.

This license governs downloadable pre-trained Typolith optical OCR model weights (`.onnx`, `.safetensors`, `.mlmodel`) and their accompanying metadata manifests (`.typolith-model.json`, `.meta.json`). For the Typolith application source code itself — as well as the default bundled layout segmentation model (`Typolith-Layout v2` shipped inside `src/typolith/assets/models/`) — see [`LICENSE`](LICENSE) (`AGPL-3.0` + commercial license).

---

## Dual-Licensing Summary

### 1. Open-Weights Non-Commercial License (`CC BY-NC-SA 4.0`)

Unless otherwise specified for a particular release, pre-trained Typolith model weights are licensed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`)** license:
- License text: <https://creativecommons.org/licenses/by-nc-sa/4.0/>

Under **CC BY-NC-SA 4.0**, you are free to download, run locally, evaluate, and adapt the weights for:
- Academic and philological research
- Personal and educational projects
- Public non-commercial libraries, archives, museums, and universities

If you distribute modified or fine-tuned derivative weights, you must provide attribution and distribute the derivative weights under the same `CC BY-NC-SA 4.0` license.

### 2. Recognized Outputs Belong Unconditionally to the User

`CC BY-NC-SA 4.0` applies **only to the model weights and derivative fine-tuned model weights**.

All recognized texts, transcriptions, editions, annotations, and exports (`PAGE XML`, `ALTO`, `TEI P5`, `TEI Lex-0`, `PDF`, `DOCX`, `HTML`, `Markdown`) produced using these models **belong unconditionally to the user or hosting institution**, without `NC` or `ShareAlike` restrictions on those outputs.

### 3. Commercial License

A separate **commercial license** is required for:
- Commercial digitization bureaus, publishing houses, and for-profit service providers
- Paid SaaS, cloud API, or hosted recognition services
- Proprietary software or hardware integration
- Using the weights or model outputs to train or distill competing commercial models

### 4. Institutional and Grant Compatibility Waivers

Public libraries, archives, and grant-funded academic projects (such as DFG or Horizon Europe initiatives) that require written licensing confirmation or specific grant compatibility terms may request an institutional license waiver via the repository.

For commercial licensing or institutional inquiries, please open an issue or contact the maintainer via <https://github.com/ourdictionary/typolith>.
