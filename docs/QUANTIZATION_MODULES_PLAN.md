# Plán kvantizačních modulů OVLABu

10. 12. 2026

Výsledky [revize a oprav z 13. 12. 2026](TRAINING_IMPLEMENTATION_REVIEW.md) pokrývají rozpočet PEFT, ověření kalibrace a pevných tenzorů, otisky po sloučení, obnovu tréninku a uzamčení providerů workflow.

Kvantizační metodu má jít vybrat v receptu a propojit s libovolným modelem, jehož plugin deklaruje potřebné schopnosti. První dodávka pokryje RTN a GPTQ ze stávajícího OVLABu, QAT INT3 s pevnými měřítky a přesnou reprodukci leonardských `q4r`, `q4g` a `q4a` na H3‑Q. Ověření na nezávislém malém modelu je součástí akceptace rozhraní.

Ve třetí fázi revize 14. 12. 2026 prošel nezávislý kvantizační modul s vlastním modelem celým lokálním řetězcem PTQ → QAT → načtení. [Výsledky, revize a zbývající kvalifikace](TRAINING_IMPLEMENTATION_REVIEW.md) zahrnují bitovou kontrolu na CPU a RTX 4090.

## Rozhraní a odpovědnosti

| Vrstva | Co vlastní |
| --- | --- |
| **OVLAB** | Registraci `module:quantization`, ověření kompatibility při plánování, uzamčení zdrojů a konfigurace, spuštění v příslušném workeru, ověření a publikaci checkpointu, obnovu tréninku a předání výstupu mezi fázemi. |
| **Kvantizační modul** | Algoritmus, pravidla zaokrouhlení, volbu podporovaného formátu, požadované kalibrační statistiky a numeriku fake kvantizace. |
| **SDK** | Verzovaná rozhraní, popis symetrického a afinního formátu, geometrii tenzorů, kódování, dekódování a kontrolu exportu bez PyTorch. |
| **Modelový plugin** | Přístup k parametrům a předzpracování, pořadí a seskupení vrstev se sdílenými vstupy, skutečný forward, případné sloučení adaptéru, aplikaci vah do cílových vrstev a deklaraci podporovaného načítání. U QAT také loss, trénovací smyčku a výběr validačního checkpointu. |

[Rozhraní v SDK](../code/packages/ovlab-policy-sdk/README.md#quantization-providers) využívají stávající registr a uzamykání verzí rozšíření. Řídicí část popisuje API, nastavení algoritmu a požadavky na runtime bez importu PyTorch. Výpočet běží ve workeru s modelem a daty. Modelový plugin vybírá podporované protokoly pro kvantizaci vah, kalibraci modelu a obě varianty QAT.

Výběr v receptu bude explicitní. Navržený zápis pro `q4g` má tuto podobu.

```yaml
training:
  mode: ptq
  quantizer:
    provider: module:quantization:quantization-standard/gptq-asymmetric
    settings:
      format: int4-asym-group/v1
      group_size: 128
      calibration: sequential
```

Při plánování se ověří průnik formátů, typů vrstev, režimu PTQ/QAT, způsobu kalibrace a způsobu načtení. Poskytovatel stanoví i geometrii skupin, dtype měřítek a podporu nulových bodů. Evidence zvlášť uvádí formát uložených vah a režim inference. První kvalifikace používá rozbalení do BF16. Pozdější packed kernel může použít stejný payload, pokud deklaruje jeho podporu a projde vlastní kontrolou.

U RTN plugin zpřístupní váhy bez kalibračních dat. U GPTQ poskytne opakovatelný průchod kalibračními vstupy a dočasnou aplikaci hotové skupiny před kalibrací následující. U AWQ zpřístupní skupiny se sdíleným vstupem a odpovídající aktivace z původní politiky. Modul rozhoduje, které statistiky použije a kdy se skupina kalibruje. Změny vah při kalibraci se dějí na pracovní kopii modelu.

## Postup implementace a podmínky dokončení

### 0. Zafixovat referenci z Leonarda

- Zapsat přesnou revizi kódu a SHA obrazu, H3‑Q checkpointu, akční hlavy a normalizace. Zafixovat vstupy v pořadí kalibrace, validační dávky, pořadí skupin a pravidlo pro sloučení QuIC.
- Použít hotový smoke `66810147` jako referenci původní implementace. Samostatně připnout revizi s RTN pro nulové kalibrační kanály, která mění numeriku GPTQ i AWQ. Každý test parity uvede verzi pravidla a použije artefakt vytvořený touto verzí. [Referenční běhy a změna pravidla](../../EuroHPC/Cineca/docs/QUIC_B_PLAN.md#1016-fáze-6f-kalibrovaná-4bitová-kvantizace-gptq-a-awq-schváleno-9-12-2026)
- Podmínka dokončení je dostupný referenční manifest, otisky kódů, měřítek a nulových bodů a bajty akcí na pevných vstupech. Dynamická metadata běhu zůstanou v evidenci mimo porovnání numerického payloadu.

### 1. Registr a předávání artefaktů

- Rozšířit `ExtensionCatalog`, `module_catalog` a účely uzamčených modulů o kvantizaci. Použít společné příkazy `module register`, `check` a `freeze` a předat zvolený modul do offline build a runtime uzávěry trénovacího workeru a konzumenta artefaktu.
- Navázat na `derived` a `checkpoint_from`. Pro první průchod použít ověřený checkpoint ID jako vstup tréninku a výstup vázat do evaluace stávající cestou. Pro plný řetězec `PEFT → PTQ → QAT → evaluace` rozšířit `checkpoint_from` na vstup trénovací fáze. Uzel předá ověřený finalizovaný checkpoint stávajícímu `resolve_training_input`. Kontrola grafu ověří cykly, chybějící producenty, profily a typy vstupů.
- Manifest odvozeného checkpointu sváže revizi a konfiguraci modulu, formát, původní checkpoint a adaptér, sloučení, preprocessing, cílové váhy a kalibrační data. Finalizace ověří inventář, SHA a geometrii před publikací. Inference při neshodě identity odmítne artefakt před aplikací vah.
- Podmínka dokončení je registrace nezávislého testovacího modulu, ověřený přenos z plánu do offline workeru a selhání před startem při nekompatibilním pluginu, formátu nebo chybějící revizi.

### 2. Přesunout stávající symetrické PTQ a QAT do modulu

- Znovu použít `QuantizedLinearLayout`, RTN, GPTQ a pevnou fake kvantizaci ze SDK. Zaregistrovat symetrické RTN/GPTQ a QAT s pevnými BF16 měřítky. Přímé volání algoritmů v OpenVLA přesměrovat přes modul. Starší recepty mají nadále stejnou numeriku a starší overlaye stejný loader.
- QAT inicializuje FP32 master váhy z finalizovaného GPTQ se stejnou šířkou a velikostí skupiny. Modul poskytne fake kvantizaci, STE, stav pro obnovu a export. Trainer převezme parametry do optimizeru a průběžný stav do stávajícího resume včetně RNG, kurzoru dat a nejlepšího validačního kandidáta. CE na akčních tokenech zůstává součástí referenčního receptu OpenVLA.
- Podmínka dokončení je bitová shoda původního a nového exportu při stejných vstupech, shoda forwardu fake kvantizace s reloadem a nepřerušený versus obnovený běh v připnutém deterministickém prostředí. GPU smoke na OpenVLA ověří výběr nejlepšího kroku, shodu pořadí dat a LR a načtení finalizovaného výstupu. Změří a zaznamená případný rozdíl vah.

### 3. Přenést `q4r`, `q4g` a `q4a` s přesnou numerikou

- Převzít z `calibrated_quant.py` formát `int4-asym-group/v1` s FP16 měřítky, skupinou 128 a nulovými body. Registrovat asymetrické RTN, sekvenční GPTQ a AWQ. Zachovat pravidla pro neaktivní vrstvy, nulové kanály, hledání měřítek a výjimky pro ořez. Uložení artefaktů v OVLABu doplní ověřenou obsahovou identitu původních vah a kalibrace.
- OpenVLA‑QuIC poskytne reprodukční režim H3‑Q. Načte původní adaptér přes `explicit-blockdiag-v1`, použije stejnou FP32 numeriku sloučení, předá společné vstupy skupin a vynechá `lm_head` a chunkovou hlavu. Chunková kalibrace použije kolátor odpovídající akční hlavě i pro podmnožinu dat. Referenci `q0` vytvoří stejný postup sloučení.
- Podmínka dokončení je bitová shoda vybraných testovacích vrstev a následně všech vrstev v kvalifikačním běhu H3‑Q na stejné A100 a ve stejném obrazu jako příslušná reference. Porovnat předzpracované vstupy, sloučené váhy, pořadí skupin, zabalené kódy, měřítka, nulové body a výsledné chunky. Ověřit každou metodu zvlášť a srovnat akce před exportem a po načtení přes běžný OVLAB provider.
- Druhý modelový plugin nebo malý nezávislý testovací plugin použije stejné poskytovatele s vlastním modelem, kalibračním průchodem a loaderem. Akceptace vyžaduje průchod registrací, plánováním, kalibrací, finalizací a načtením bez závislosti na OpenVLA.

### 4. Rozšířit QAT na asymetrické artefakty

- Definovat samostatné recepty inicializované z `q4g` a `q4a`. Začít s pevnými FP16 skupinovými měřítky a nulovými body. U AWQ zachovat také transformaci vstupních kanálů. Před prvním krokem musí fake kvantizace přesně obnovit výstup vstupního artefaktu. Změna formátu nebo neslučitelné měřítko je chyba plánování.
- Pro H3‑Q využít chunkovou regresní ztrátu a ověřené oddělení kalibračních, trénovacích a validačních epizod. Výstup zapsat stejným formátem jako PTQ včetně původu a zvoleného validačního kroku. Naučitelná měřítka a nové cíle loss mají vlastní recept a kvalifikační testy.
- Podmínka dokončení je bitová shoda fake forwardu a reloadu exportu, kontrola stavu po resume a offline srovnání s výchozím PTQ při stejném rozpočtu zabalených vah. První párové rollouty následují až po těchto kontrolách.

## Pořadí práce a ověření

Referenci lze připravovat souběžně s registrem. Po zafixování rozhraní mohou symetrický PTQ/QAT a port `q4r`, `q4g`, `q4a` pokračovat souběžně. Propojení trénovacích uzlů se nejprve ověří s již finalizovanými artefakty. Asymetrické QAT navazuje na ověřený PTQ formát a loader. Každá etapa má vlastní commit po ověření.

Po dokončení jednotlivých etap proběhne společná revize identity artefaktů, reprodukce starších konfigurací a obnovy. Kontejnerová kvalifikace použije stávající execution backend. Delší párové rollouty spouštíme až po potvrzení bitové parity a po nejmenším funkčním pilotu na známých resetech. Odděleně zaznamenáme úspěšnost, velikost uložených vah, skutečný režim inference a VRAM.

Související části repo dokumentace jsou [dosavadní ověření kvantizace](TRAINING_QUANTIZATION_EVALUATION_PLAN.md), [architektura modulů](MODULE_ARCHITECTURE.md) a [běh na Leonardu](HPC_EXECUTION.md).

## Stav offline implementace a ověření

- `module:quantization` má společný registr, kontrolu kompatibility a obsahově uzamčený balík. Plán eviduje verzi poskytovatele, nastavení a jeho kalibrační protokol. Worker a finalizátor ověřují balík připojený jen pro čtení. Symetrický export dál používá formát `ovlab.openvla-ptq/v1`. Recepty bez vybraného modulu zachovávají stávající cestu.
- `config.train.checkpoint_from` umožňuje předat finalizovaný checkpoint mezi dvěma trénovacími uzly. OpenVLA QAT přijímá GPTQ se stejnou bází, šířkou a velikostí skupiny. Workflow eviduje otisk vstupního artefaktu i skutečně použité konfigurace. [Dokumentace workflow](EXPERIMENT_WORKFLOW.md)
- Symetrické RTN, GPTQ a QAT dávají na malém OpenVLA modelu bitově shodné soubory `manifest.json` a `weights.safetensors` v původní i modulární cestě. Ve stávajícím offline kontejneru se podařilo ověřit uzamčený modul připojený jen pro čtení a vypočítat GPTQ na malé vrstvě. Samostatný test prohnal uzamčený modul trénovacím workerem, finalizátorem a ověřením publikovaného checkpointu u testovacího pluginu. [Otisky exportů na CPU](../runs/quantization-offline-2026-12-10/openvla-module-export-parity-cpu.json)
- Asymetrické `q4r`, `q4g` a `q4a` byly přímo porovnány s připnutým `calibrated_quant.py` na čtyřvrstvém CPU modelu. Souhlasilo 12, 12 a 15 uložených tenzorů. U asymetrického QAT inicializovaného z GPTQ i AWQ vyšly bitově stejně master váhy, LR a zabalený export u nepřerušeného a obnoveného běhu na malém modelu. [CPU evidence](../runs/quantization-offline-2026-12-10/asymmetric-reference-parity-cpu.json)
- Na RTX 4090 se proti připnuté referenci bitově shodlo všech 436 cílových vrstev H3‑Q u všech tří variant. Souhlasilo 1 308 tenzorů pro `q4r`, 1 308 pro `q4g` a 1 739 pro `q4a`. U každé varianty souhlasilo také 224 hodnot ze čtyř akčních chunků po načtení do čerstvé politiky. GPTQ a AWQ použily stejné čtyři lokální kalibrační snímky v pořadí uloženém v manifestu. [H3‑Q q4r](../runs/quantization-offline-2026-12-10/h3-q4r-rtx4090/result.json) · [H3‑Q q4g](../runs/quantization-offline-2026-12-10/h3-full-parity-rtx4090/q4g/result.json) · [H3‑Q q4a](../runs/quantization-offline-2026-12-10/h3-full-parity-rtx4090/q4a/result.json)
- Lokální QAT pilot vyšel z úplných overlayů `q4g` i `q4a` a tři kroky trénoval projekci `language_model.model.layers.31.mlp.down_proj` s regresní ztrátou H3‑Q na akčních chunkech. Obnova po prvním kroku dala shodný datový sled, LR, normy, FP32 master váhy i zabalený export jako nepřerušené tři kroky. U každého exportu souhlasilo po načtení do čerstvé politiky všech 224 hodnot z pevných vstupů. [GPTQ → QAT](../runs/quantization-offline-2026-12-10/h3-qat-layer-rtx4090/q4g/result.json) · [AWQ → QAT](../runs/quantization-offline-2026-12-10/h3-qat-layer-rtx4090/q4a/result.json)
- V lokálním LIBERO‑10 proběhly dva párové piloty. Každý porovnal PTQ a odpovídající QAT export na úloze 0, resetu 0 a seedu 7. Souhlasily identita resetu a bajty úvodního snímku. Všechny čtyři běhy vykonaly 16 kroků a skončily na limitu bez splnění úlohy. Záznam obsahuje SHA manifestů, odeslané akce, signály simulátoru a renderer Mesa llvmpipe. [Rollout GPTQ](../runs/quantization-offline-2026-12-10/paired-rollout-rtx4090/q4g/result.json) · [Rollout AWQ](../runs/quantization-offline-2026-12-10/paired-rollout-rtx4090/q4a/result.json)

## Ověření workflow H3‑Q

OpenVLA‑QuIC registruje `openvla-quic-ptq` a `openvla-quic-qat`. Workflow předává finalizovaný adaptér a akční hlavu z PEFT do PTQ a finalizovaný GPTQ nebo AWQ overlay do QAT. Evaluace přijímá oba druhy odvozených checkpointů. Důkaz o předání zahrnuje otisky adaptéru, akční hlavy, manifestu a zabalených vah. Plán smoke workflow prošel s pěti trénovacími a čtyřmi evaluačními fázemi. [Recept workflow](../external/ovlab-plugin-openvla-quic/examples/h3-q-workflow.yaml)

Algoritmy a dekodér INT4 zůstávají společné. Plugin vlastní přípravu chunků, výběr aktivních vrstev a maskovaný L1 cíl. QAT používá společné plánování dávek, obnovu, LR a výpočet norem. Výchozí GPTQ/AWQ je platný validační kandidát v kroku 0. Inferenční overlay obsahuje zabalené INT4 váhy, které policy při startu rekonstruuje do BF16.

Standardní QuIC policy provider na RTX 4090 rekonstruoval všech 436 cílových vrstev u GPTQ i AWQ. Po načtení se všech 224 hodnot ze čtyř akčních chunků u každé metody bitově shodlo s uloženou referencí ve formátu float32. [Ověření načtení](../runs/quantization-offline-2026-12-10/h3-workflow-local/provider-reload.json)

Lokální QAT worker na RTX 4090 použil oba dříve kvalifikované kompletní overlaye s doplněnou identitou archivních kalibračních vzorků. Nad indexovanými RLDS daty LIBERO dokončil tři kroky po obnově z prvního kroku se startovní LR 0,01. Validační L1 byla u GPTQ 0,0501 před tréninkem a 2,8541 na konci. U AWQ byla 0,0538 před tréninkem a 3,9137 na konci. Oba exporty vybraly krok 0 a jejich soubory vah měly stejný SHA-256 jako příslušný vstupní overlay. CPU regrese potvrdila shodu nepřerušeného a obnoveného běhu pro FP32 master váhy, LR, normy a pořadí vzorků. [GPTQ worker](../runs/quantization-offline-2026-12-10/h3-workflow-local/qat-worker-q4g/qualification.json) · [AWQ worker](../runs/quantization-offline-2026-12-10/h3-workflow-local/qat-worker-q4a/qualification.json)

Celkem prošlo 316 lokálních testů tréninku, workflow, checkpointů, spouštěcích backendů, párových statistik a pluginu. V dostupném obrazu finalizátoru bez sítě prošla kontrola všech 1 739 tenzorů AWQ v read-only mountu s připojenými aktuálními zdroji. [Kontejnerový záznam](../runs/quantization-offline-2026-12-10/h3-workflow-local/finalizer-container.log)

Dva lokální páry LIBERO porovnaly PTQ s QAT exportem workeru. V obou párech se shodoval reset, první RGB snímek i posloupnost poslaných akcí. Všechny čtyři běhy skončily na limitu 16 kroků. Tyto páry ověřují použitelnost exportu při evaluaci. [GPTQ pár](../runs/quantization-offline-2026-12-10/h3-workflow-local/paired/q4g/result.json) · [AWQ pár](../runs/quantization-offline-2026-12-10/h3-workflow-local/paired/q4a/result.json)

Lokální ověření používá registrovaný pracovní strom pluginu. Publikovaná revize ve výchozím registru se mění při vydání pluginu. H3‑Q PTQ a QAT v tomto workflow používají jeden GPU proces. Pro kvalifikaci na A100 potřebujeme otisk původního obrazu, uspořádané kalibrační vstupy a odpovídající referenční výstupy. Následuje ověření nasazení na více GPU a párová evaluace LIBERO se stabilními resety, seedy a úplným rozpočtem kroků.
