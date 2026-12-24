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
- Použít hotový smoke `66810147` jako referenci původní implementace. Samostatně připnout revizi s RTN pro nulové kalibrační kanály, která mění numeriku GPTQ i AWQ. Každý test parity uvede verzi pravidla a použije artefakt vytvořený touto verzí. [Referenční běhy a změna pravidla](measurements/local-qualification-20261210.json)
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
- Symetrické RTN, GPTQ a QAT dávají na malém OpenVLA modelu bitově shodné soubory `manifest.json` a `weights.safetensors` v původní i modulární cestě. Ve stávajícím offline kontejneru se podařilo ověřit uzamčený modul připojený jen pro čtení a vypočítat GPTQ na malé vrstvě. Samostatný test prohnal uzamčený modul trénovacím workerem, finalizátorem a ověřením publikovaného checkpointu u testovacího pluginu. [Otisky exportů na CPU](measurements/local-qualification-20261210.json)
- Asymetrické `q4r`, `q4g` a `q4a` byly přímo porovnány s připnutým `calibrated_quant.py` na čtyřvrstvém CPU modelu. Souhlasilo 12, 12 a 15 uložených tenzorů. U asymetrického QAT inicializovaného z GPTQ i AWQ vyšly bitově stejně master váhy, LR a zabalený export u nepřerušeného a obnoveného běhu na malém modelu. [CPU evidence](measurements/local-qualification-20261210.json)
- Na RTX 4090 se proti připnuté referenci bitově shodlo všech 436 cílových vrstev H3‑Q u všech tří variant. Souhlasilo 1 308 tenzorů pro `q4r`, 1 308 pro `q4g` a 1 739 pro `q4a`. U každé varianty souhlasilo také 224 hodnot ze čtyř akčních chunků po načtení do čerstvé politiky. GPTQ a AWQ použily stejné čtyři lokální kalibrační snímky v pořadí uloženém v manifestu. [H3‑Q q4r](measurements/local-qualification-20261210.json) · [H3‑Q q4g](measurements/local-qualification-20261210.json) · [H3‑Q q4a](measurements/local-qualification-20261210.json)
- Lokální QAT pilot vyšel z úplných overlayů `q4g` i `q4a` a tři kroky trénoval projekci `language_model.model.layers.31.mlp.down_proj` s regresní ztrátou H3‑Q na akčních chunkech. Obnova po prvním kroku dala shodný datový sled, LR, normy, FP32 master váhy i zabalený export jako nepřerušené tři kroky. U každého exportu souhlasilo po načtení do čerstvé politiky všech 224 hodnot z pevných vstupů. [GPTQ → QAT](measurements/local-qualification-20261210.json) · [AWQ → QAT](measurements/local-qualification-20261210.json)
- V lokálním LIBERO‑10 proběhly dva párové piloty. Každý porovnal PTQ a odpovídající QAT export na úloze 0, resetu 0 a seedu 7. Souhlasily identita resetu a bajty úvodního snímku. Všechny čtyři běhy vykonaly 16 kroků a skončily na limitu bez splnění úlohy. Záznam obsahuje SHA manifestů, odeslané akce, signály simulátoru a renderer Mesa llvmpipe. [Rollout GPTQ](measurements/local-qualification-20261210.json) · [Rollout AWQ](measurements/local-qualification-20261210.json)

## Ověření workflow H3‑Q

OpenVLA‑QuIC registruje `openvla-quic-ptq` a `openvla-quic-qat`. Workflow předává finalizovaný adaptér a akční hlavu z PEFT do PTQ a finalizovaný GPTQ nebo AWQ overlay do QAT. Evaluace přijímá oba druhy odvozených checkpointů. Důkaz o předání zahrnuje otisky adaptéru, akční hlavy, manifestu a zabalených vah. Plán smoke workflow prošel s pěti trénovacími a čtyřmi evaluačními fázemi. [Recept workflow](measurements/implementation-sources-20261212.json) (`ovlab-plugin-openvla-quic@9a4f3af/h3-q-workflow.yaml`)

Algoritmy a dekodér INT4 zůstávají společné. Plugin vlastní přípravu chunků, výběr aktivních vrstev a maskovaný L1 cíl. QAT používá společné plánování dávek, obnovu, LR a výpočet norem. Výchozí GPTQ/AWQ je platný validační kandidát v kroku 0. Inferenční overlay obsahuje zabalené INT4 váhy, které policy při startu rekonstruuje do BF16.

Standardní QuIC policy provider na RTX 4090 rekonstruoval všech 436 cílových vrstev u GPTQ i AWQ. Po načtení se všech 224 hodnot ze čtyř akčních chunků u každé metody bitově shodlo s uloženou referencí ve formátu float32. [Ověření načtení](measurements/local-qualification-20261210.json)

Lokální QAT worker na RTX 4090 použil oba dříve kvalifikované kompletní overlaye s doplněnou identitou archivních kalibračních vzorků. Nad indexovanými RLDS daty LIBERO dokončil tři kroky po obnově z prvního kroku se startovní LR 0,01. Validační L1 byla u GPTQ 0,0501 před tréninkem a 2,8541 na konci. U AWQ byla 0,0538 před tréninkem a 3,9137 na konci. Oba exporty vybraly krok 0 a jejich soubory vah měly stejný SHA-256 jako příslušný vstupní overlay. CPU regrese potvrdila shodu nepřerušeného a obnoveného běhu pro FP32 master váhy, LR, normy a pořadí vzorků. [GPTQ worker](measurements/local-qualification-20261210.json) · [AWQ worker](measurements/local-qualification-20261210.json)

Celkem prošlo 316 lokálních testů tréninku, workflow, checkpointů, spouštěcích backendů, párových statistik a pluginu. V dostupném obrazu finalizátoru bez sítě prošla kontrola všech 1 739 tenzorů AWQ v read-only mountu s připojenými aktuálními zdroji. [Kontejnerový záznam](measurements/local-qualification-20261210.json)

Dva lokální páry LIBERO porovnaly PTQ s QAT exportem workeru. V obou párech se shodoval reset, první RGB snímek i posloupnost poslaných akcí. Všechny čtyři běhy skončily na limitu 16 kroků. Tyto páry ověřují použitelnost exportu při evaluaci. [GPTQ pár](measurements/local-qualification-20261210.json) · [AWQ pár](measurements/local-qualification-20261210.json)

Lokální ověření používá registrovaný pracovní strom pluginu. Publikovaná revize ve výchozím registru se mění při vydání pluginu. H3‑Q PTQ a QAT v tomto workflow používají jeden GPU proces. Pro kvalifikaci na A100 potřebujeme otisk původního obrazu, uspořádané kalibrační vstupy a odpovídající referenční výstupy. Následuje ověření nasazení na více GPU a párová evaluace LIBERO se stabilními resety, seedy a úplným rozpočtem kroků.

## Porovnání s nasazením tdequant na Leonardu, 24. 12. 2026

H3-Q používá pro GPTQ `q4g` formát `int4-asym-group/v1`. [Dekodér SDK](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/affine_int4.py)
čte dvojice kódů od nižšího půlbajtu, měřítka FP16 a nulové body U8.
Ve skupinách po 128 sloupcích počítá `(q - zero) * scale` ve FP32. Výchozí hustý backend
při načtení uloží výsledek do původních hustých vah. U BF16 modelu je proto
`load_format` roven `dequantized_bf16`. Velikost souboru s kódy sama o sobě
nevypovídá o paměti GPU po načtení.

Referenční `q4gd` drží na GPU zabalené kódy. Triton připraví dočasnou
BF16 matici při každém volání vrstvy a násobení provede PyTorch přes
`linear`. Varianta `q4gc` navíc zachytí vybrané bloky do CUDA graphs.
Převod do NF4 by změnil reprezentovatelné hodnoty i konkrétní kalibrované
váhy. Standardní cesta bitsandbytes pro NF4 v pluginu má vlastní konfiguraci
včetně dvojité kvantizace.

### Rozsah přímého ověření

Job `281813` na jedné A100-SXM 64 GB použil archivní H3-Q LIBERO-10
GPTQ kalibraci z referenční sondy `87616`. Zkontroloval otisky souborů
a každou vrstvu načetl přes `decode_layer` z OVLABu `603672a`. Porovnal
rozbalené BF16 matice s výstupem Tritonu a poté výsledky obou lineárních
operací pro shodný náhodný BF16 vstup délky 287, seed 42, bez biasu.
Ve [436 vrstvách se 14 různými tvary](measurements/leonardo-281813-gptq.csv) se shodovaly všechny bity
7 275 659 264 hodnot vah i 539 486 528 výstupních hodnot.

| Součet přes testované vrstvy | Bajty |
| --- | ---: |
| Husté váhy BF16 | 14 551 318 528 |
| INT4 kódy, měřítka a nulové body | 3 808 389 184 |
| Buffery referenčních vrstev včetně indexů | 3 820 742 208 |

Jde o součty velikostí tenzorů. Sonda měřila vrstvy postupně. Celková
VRAM politiky, špička při načítání, latence, shoda akcí a přehrání grafů
vyžadují samostatný test celé politiky. Referenční sonda CINECA `87616`
uvádí 15,15 GB a 48,7 ms pro BF16, 4,42 GB a 91,6 ms pro `tdequant`
a 4,42 GB a 60,8 ms s grafy. Tyto hodnoty patří referenční implementaci.

| Vstup sondy | SHA-256 |
| --- | --- |
| `weights.safetensors` | `54dc50d2dfcdaa65cfddfcdb3574f09cb568125a01299f17d5aef5795fc69c40` |
| `quant.json` | `8212b9c874f36ac1fa578431008ded5d29520de2ff1638149097a2bdff67ca69` |
| `int4_kernels.py` | `a176778ee0c357c494d82f2f4a51c6f478113b8a752a47ff6ccc064dff40ea1b` |
| SIF | `c18e26208596bbbab7e9b041c145e182d675fb3708bee0d3d3a02268a3b001b9` |

### Doporučené rozdělení odpovědností

1. Zachovat kalibraci, QAT a formát checkpointu. Volbu realizace inference
   uložit do identity běhu odděleně od metody kvantizace.
2. V modulu zavést volitelnou implementaci lineární vrstvy s Tritonem.
   SDK popíše podporovaný formát, dtype, zařízení a geometrii. Hostitelská
   kontrola musí fungovat i bez CUDA a Tritonu.
3. Plugin po ověření příslušnosti k základnímu modelu a sloučeným vahám
   nahradí podporované lineární vrstvy. Zaznamená skutečný počet nahrazených
   vrstev, důvod každé výjimky a paměť po načtení i ve špičce. Výslovný
   požadavek na plné pokrytí musí při nepodporované vrstvě selhat.
4. První kvalifikaci omezit na afinní INT4 se skupinou 128 bez kanálového
   přepočtu AWQ. Symetrické overlaye OpenVLA mají jiné kódování. Samostatně
   ověřit bias, celé akční chunky, rollouty a teprve poté CUDA graphs.

## Nasazení afinního INT4 v OVLABu, 24. 12. 2026

[Konfigurace a ověření vrstvy](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/affine_inference.py)
jsou společné pro modelové pluginy. [Triton kernel](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/_triton_int4.py)
se načítá až v GPU procesu. Konfigurace inference je součástí identity
nasazení politiky. Volba backendu nemění checkpoint, otisk kalibračního
modulu ani algoritmus PTQ nebo QAT.

Vývojový plugin OpenVLA-QuIC přijímá v politice tuto konfiguraci.

```yaml
settings:
  quic:
    inference:
      backend: triton_tdequant
      require_full_coverage: true
      cuda_graphs: true
```

Hustá rekonstrukce zůstává výchozí. Pro ekvivalent `q4gd` vypněte grafy.
Backend vyžaduje BF16 na CUDA od SM80, GPTQ v `int4-asym-group/v1` se
skupinami po 128 a úplnou sadu otisků sloučených vah. Vynechávané hlavy
určuje plugin. Všechny vybrané vrstvy musí být kompatibilní. AWQ, RTN
a symetrické overlaye vyžadují vlastní podporu. Před nasazením je třeba
použít aktualizovaný plugin a SDK i v obrazu politiky.

### Výsledky

Na A100 v úloze `293814` prošlo 436 vrstev ze stejného původního artefaktu
jako v úloze `281813`. Bitově se shodovaly váhy a výstupy nového kernelu
s původním Tritonem a hustým výpočtem. Samostatná kontrola porovnala také
výstupy s biasem. Test používal 287 tokenů a 14 různých geometrií.

Na RTX 4090 proběhla nová kalibrace H3-Q s indexy 41, 265, 394 a 430.
Soubor kvantovaných vah měl stejný SHA-256 jako v lokální referenci
z 10. prosince. Nový manifest navíc obsahuje otisky sloučených vrstev.
Všechny tři režimy po načtení přes provider reprodukovaly 224 hodnot
FP32 původních čtyř chunků 8 × 7 bitově přesně.

| Režim | Po načtení | Po inferenci | Špička inference | Medián po zahřátí |
| --- | ---: | ---: | ---: | ---: |
| Hustý GPTQ | 15,17 GB | 15,17 GB | 15,20 GB | 96,3 ms |
| Triton | 4,43 GB | 4,43 GB | 4,54 GB | 163,6 ms |
| Triton s grafy | 4,43 GB | 5,83 GB | 5,94 GB | 94,8 ms |

[Měření a otisky](measurements/affine-inference-20261224.json) uvádějí
alokace PyTorch v bajtech. Tabulka používá desetinné GB. Špička při načítání dosáhla
15,64 GB pro obě sbalené varianty, protože se nejprve načetl hustý model.
Po prvním průchodu jsme měřili čtyři série po čtyřech predikcích
včetně předzpracování. Každá série končila synchronizací CUDA. Tabulka
uvádí medián čtyř průměrných časů na volání. Dřívější průchod s grafy měl
medián 97,5 ms. Tato malá sonda neurčuje vítěze mezi grafy a hustou
rekonstrukcí a neodhaduje úspěšnost v LIBERO.

Grafy se zachytávají pro nejvýše dva tvary vstupu každého z 35 bloků.
První průchod včetně zachycení vyšel přibližně na 3,94 s na volání.
Při 20 predikcích bylo použito 67 grafů, 380 přehrání a 320 přímých volání
bloků. Přímá volání zachovávají INT4 váhy. Dodatečný průchod přes rozhraní
provideru vrátil přesně shodný chunk a zvýšil počet přehrání na 415.
Na A100 dosud zbývá porovnat celé politiky a párové rollouty.

### Kontejnerová kontrola

Ověřená kombinace zahrnuje SDK `f4ef369`, plugin OpenVLA-QuIC `9244c5e`,
PyTorch a Triton 2.2.0. Lokální obraz QuIC obsahoval Triton, chyběl v něm
překladač C. Zkouška s připojeným GCC i samostatný odvozený obraz
s lokálními balíčky GCC a aktuálními zdroji prošly na RTX 4090 bez sítě
s kořenovým souborovým systémem jen pro čtení. Privátní `/tmp` umožňoval
spouštění zkompilovaného kódu. Zkouška porovnala lineární vrstvu 129 → 33
s biasem při délkách 3, 287 a 3, se dvěma zachyceními a třemi přehráními.
Sestavení online vrstvy s GCC bylo po pěti minutách přerušeno. Čisté
sestavení celého aktualizovaného Dockerfile zbývá ověřit. Měření celého
modelu výše proběhlo v místním prostředí Pythonu.

### Druhá kontrola na RTX 4090 v kontejneru

Celý model H3-Q se 436 kvantovanými vrstvami prošel i v odvozeném
offline obrazu s GCC. Kontejner běžel pod UID 10001, bez sítě a se
zdroji, modelem a artefakty připojenými jen pro čtení. Poslední běh
použil SDK `e77be4d` a plugin `b6c9fd7`. Vývojové zdroje lze na tomto
pracovišti vybrat pomocí
`OVLAB_EXTENSION_REGISTRY=configs/extensions/training-plugins.local.json`.
Výchozí registr obsahuje dříve publikované verze. Čisté sestavení
nového obrazu z Dockerfile zůstává samostatným krokem.

V rámci téhož obrazu s cuBLASLt 12.1.0 vydaly hustá rekonstrukce,
Triton a Triton s grafy bitově stejné čtyři chunky. Každý průchod
zahrnoval čtyři predikce, po něm následovaly čtyři opakované průchody
a ověření první predikce přes rozhraní provideru.

| Režim v kontejneru | Alokace po inferenci | Špička inference | Medián po zahřátí |
| --- | ---: | ---: | ---: |
| Hustý GPTQ | 15,17 GB | 15,20 GB | 107,4 ms |
| Triton | 4,43 GB | 4,54 GB | 169,3 ms |
| Triton s grafy před sdílením streamu | 5,83 GB | 5,94 GB | 108,8 ms |
| Triton s grafy po sdílení streamu | 4,79 GB | 4,90 GB | 110,6 ms |

Bloky nyní pro zachycení používají jeden pomocný CUDA stream a každý
graf má stále vlastní paměťový fond. Po 415 přehráních a 320 přímých
voláních klesla alokace o 1 040 187 392 bajtů. Po uzavření provideru
zůstalo alokováno 64 MiB. Špička při načítání sbalené varianty zůstala
15,64 GB. Ověření platí pro tuto sadu vstupů a neurčuje úspěšnost rolloutů.

**Bitová shoda mezi prostředími závisí i na cuBLAS.** Pro stejné
váhy, tokeny, masky a zpracované obrazové vstupy se kontejner lišil
od lokální reference ve 218 z 224 hodnot FP32. Největší absolutní
odchylka byla 0,0096331. Ve stejném obrazu jsme při dalším spuštění
nahradili pouze dvojici knihoven cuBLAS a cuBLASLt verzí 12.1.3
z hostitele. Triton s grafy i bez nich pak přesně reprodukoval
všech 224 hodnot lokální reference. SDK čte verzi již načtené
cuBLASLt a verzi cuDNN. Plugin předává tato čísla v identitě workeru,
zatímco čítače grafů a alokace se ukládají do telemetrie.
[Výsledky včetně otisků a jednotlivých časů](measurements/affine-inference-20261224.json)
jsou v části `rtx4090.container_review`.
