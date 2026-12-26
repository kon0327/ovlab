# H3-Q v OVLABu na Leonardu a RTX 4090

26. 12. 2026 · [První série měření](measurements/leonardo-h3q-20261226.json) · [Shoda s archivem a kontrola QAT](measurements/leonardo-h3q-parity-20261226.json) · [Spuštění s vývojovým registrem](QUIC_ACTION_CHUNKS.md)

**Nová GPTQ kalibrace H3-Q ze stejných 256 vstupů na A100 vytvořila bitově shodný soubor vah jako původní studie.** Shoda se týká všech 436 cílových vrstev. Pro reprodukci jsme použili původní vytrénovaný adaptér. Samostatný trénink z původních dat ověřujeme proti archivu po jednotlivých krocích.

Při stejném počtu GPU se obnovený trénink shodoval bit po bitu se souvislým během. Ověřili jsme čtyři kroky AdamW na skutečných vahách OpenVLA-7B a čtyřech demonstracích LIBERO-10 a samostatně 100 kroků QAT. Tyto kontroly měří reprodukovatelnost. Úspěšnost v simulátoru z nich nelze odvodit.

## Kterou verzi použít

Pro reprodukci receptu vyberte lokální vývojový registr. Měření na A100, trénink na 10 000 kroků a srovnání 500 párů používají SDK `39ef9b2`, sdílenou podporu OpenVLA `9ade120`, plugin `ovlab-plugin-openvla-quic@8640121` a upstreamy `openvla-quic@8ee913f` a `quic-peft-vla@7aa4904`. Pro výpočet neinferiority je potřeba OVLAB od `438187b`.

Novější plugin `81282d5` používá `openvla-quic@b931089`. [Samostatné ověření aktualizace](#vazba-operátorů-na-adaptér) rozlišuje obě verze. Při současné instalaci více variant OpenVLA zvolte stejnou revizi sdílené podpory pro všechny. Tyto změny zatím nejsou v publikovaném registru. Po změně zdrojů sestavte nové obrazy přes `./ovlab plugin build openvla-quic`.

První série používala SDK `3f1f6ef`, podporu `923bc65` a plugin `ca0b6e9`. Starší deskriptory mohly uvádět zastaralou revizi `provider.source_commit`. Při porovnání těchto běhů jsme proto kontrolovali otisky souborů a vah. Nový plugin odvozuje revizi poskytovatele ze stejné specifikace jako jeho konfigurace.

### Které adaptéry načte nová revize

Poznámka o `9e0288c` v předávacím dokumentu EuroHPC `Cineca/docs/UPSTREAM_PLAN.md` z commitu `dd81cad` odpovídá staršímu vývojovému pluginu. Pro OVLAB jsme ověřili [výchozí registr](../plugins/registry.json) a manifesty jednotlivých revizí pluginu. Ze souborů příslušných Git revizí jsme přepočítali otisky integrace a metody a zavolali `bound_adapter_host_identity` z `b931089`.

| Zdroj adaptéru | Plugin | OpenVLA-QuIC | QuIC-PEFT-VLA | Kontrola zdrojů v `b931089` |
| --- | --- | --- | --- | --- |
| Výchozí registr k 26. 12. | `599d010` | `cca67fa` | `e727b31` | Přijato |
| Starší vývojová verze | `b95867f` | `9e0288c` | `7aa4904` | Odmítnuto |
| Rozběhnutý trénink H3-Q | `8640121` | `8ee913f` | `7aa4904` | Přijato |
| Nová vývojová verze | `81282d5` | `b931089` | `7aa4904` | Přijato |

Tabulka ověřuje pouze dva otisky zdrojů. Při načítání se kontrolují také další vlastnosti modelu a adaptéru. Změnu identity základního checkpointu kontrola odmítla ve všech čtyřech případech. Pro reprodukci adaptéru z `9e0288c` zachovejte původní prostředí a původní manifest.

## Shoda dat s původním trenérem

Na stejných čtyřech záznamech TFDS jsme porovnali přípravu NPZ z upstreamu a přímé indexování RLDS v OVLABu. Při stejném seedu 42 vybral původní trenér pro validaci epizodu 0 a výchozí algoritmus OVLABu epizodu 1. I po ručním sjednocení rozdělení se normalizované akce lišily u všech 64 vzorků. Největší rozdíl byl 2,38 × 10⁻⁷.

H3-Q nyní seskupuje epizody podle první instrukce. Uvnitř skupiny je řadí podle SHA-256 z `seed:episode_id`. Čísla řádků v trénovacím indexu určuje lexikografické pořadí ID a původní časový krok. Kvantily se počítají v FP64 z trénovacích akcí a samotné cíle se normalizují v FP32. PTQ používá stejný výběr a přebírá uložené statistiky. Jde o volitelné nastavení. Dosavadní profily beze změny používají původní pravidla OVLABu.

Výsledkem je shoda rozdělení, statistik a všech bajtů vstupních tokenů, obrazových tenzorů, akcí a masek pro **48 trénovacích a 16 validačních vzorků**. Ověření proběhlo i v novém trénovacím Docker obrazu. Test `tests/test_h3_q_inputs.py` v pluginu používá generované epizody včetně neúplných koncových oken.

Na Leonardu jsme tento upravený profil zopakovali na dvou A100 se zdroji připojenými pro čtení. Nepřerušená úloha 405314 běžela na lrdn0040. Úloha 405311 na lrdn3046 uložila stav po druhém kroku. Úloha 405321 na lrdn0090 dokončila trénink. Kontrola 405326 potvrdila bitovou shodu všech čtyř porovnávaných stavů, exportu i výstupu po načtení. Trénovací L1 klesla z 0,5426 na 0,3654. Na jedné validační dávce byla po čtyřech krocích L1 rovna 0,3502.

Čtyři demonstrace jsme pro test uložili do jediného shardu. Jejich TFDS ID se tím změnila. Proto jsme další porovnání provedli na původních datech.

### Všech 32 shardů LIBERO-10

Úloha 405840 ověřila shodu rozdělení, statistik a trénovacích dat s archivními NPZ. Streamovaná validace procházela správné snímky v jiném pořadí. Při výběru každého desátého vzorku by se změnila i množina validačních vstupů. Pro mezivalidaci proto používáme samostatný index. Úloha 406697 ověřila výsledek po této změně.

| Porovnání s archivem | Rozsah | Co se shoduje |
| --- | ---: | --- |
| Trénink | 336 epizod, 90 124 snímků | Pořadí ID, RGB, instrukce, normalizovaná okna akcí a masky |
| Validace | 43 epizod, 11 345 snímků | Pořadí ID a bajty tokenů, obrazových tenzorů, akcí a masek |
| GPTQ | 256 trénovacích snímků | Vybrané indexy a stejné čtyři vstupní tenzory |

Skript `scripts/compare-h3-trace.py` v pluginu přehrál na CPU s PyTorch 2.2 všech 10 000 kroků archivního plánu. Shodovalo se všech 159 996 indexů i každá hodnota LR, včetně neúplné dávky v kroku 5 633 a pokračování po krocích 2 495, 5 009 a 7 542. Ověřil také 19 termínů mezivalidace a tři trvalé exporty. Shodu nově natrénovaných vah musí ověřit samostatný trénink.

### Obnova s mezivalidací na dvou A100

Úloha 406751 uložila stav po druhém ze čtyř kroků. Úloha 406885 na jiném uzlu provedla souvislý běh i pokračování. Pro oba procesy po krocích 2 a 4 se shodovaly váhy, AdamW, stav generátorů a kurzor. Po krocích 1 až 3 se shodovaly také validační metriky a soubory všech tří exportů. Všechny položky předchozího srovnání 405326 včetně vah, gradientových norem a predikce po načtení zůstaly stejné i po zapnutí mezivalidace.

## Kontrola obnovy napříč velikostmi alokace

Následující série proběhla před sjednocením dat s upstreamem. Ověřuje trénink a export se standardním rozdělením OVLABu. Její váhy se proto porovnávají jen uvnitř této série.

| A100 | Dávka na GPU | Nepřerušený běh a první segment | Druhý segment | Zkontrolované stavy | Špička alokace na GPU |
| ---: | ---: | --- | --- | ---: | ---: |
| 1 | 8 | 403699 · lrdn0090 | 403777 · lrdn2856 | 2 | 17,49 GiB |
| 2 | 4 | 403749 · lrdn2863 | 403851 · lrdn3069 | 4 | 17,73 GiB |
| 4 | 2 | 403794 · lrdn2378 | 403869 · lrdn0133 | 8 | 17,76 GiB |

První série použila ověřený SIF OVLABu s tehdejšími zdroji připojenými pro čtení. Každá úloha běžela na jednom uzlu. UUID zařízení potvrzují počty GPU. Distribuované běhy použily DDP a NCCL. K přerušení došlo na hranici kroku optimalizátoru přes rozhraní pro obnovu. První segment a jeho pokračování měly vždy stejný počet GPU.

Job 404177 pro každý proces po krocích 2 a 4 porovnal bajty tenzorů, stav AdamW, stav generátorů náhodných čísel a pozici v datech. Z uloženého stavu vynechal provozní údaje o využití paměti. Dále zkontroloval pořadí vzorků, ztrátu, LR, normy obou skupin, clipping, validaci, obě sady exportovaných vah a uložený referenční výstup. Všech 423 trénovatelných tenzorů QuIC i čtyři tenzory hlavy se změnily. Po opětovném načtení byla maximální odchylka výstupu nulová.

Mezi počty GPU zůstaly shodné pořadí vzorků, normalizace a velikost globální dávky. Výsledné váhy se mezi alokacemi liší. Změna dělení dávky mění i numeriku výpočtu. Jedna validační dávka v testu obsahuje podle alokace 8, 4 nebo 2 vzorky. Validační ztráty proto porovnáváme jen v rámci stejné alokace.

### Referenční LoRA na dvou A100

Kontrolní běh na stejných vzorcích použil LoRA s rankem 32, alpha 16, vrcholovým LR 0,0002 a stejnou akční hlavou. Úlohy 404747 a 404857 běžely na lrdn1522 a lrdn0458. Kontrola 405064 potvrdila bitovou shodu stavu obou procesů po krocích 2 a 4, včetně shody exportu a kontrolního výstupu. Změnilo se všech 846 tenzorů LoRA a čtyři tenzory hlavy. Celkem se trénovalo 109 988 408 parametrů.

### Kontejnerová cesta

Příkaz `ovlab plugin build openvla-quic --offline` použil již připravené zdroje pluginů. Při sestavení Docker čerpal některé závislosti z repozitářů distribuce a PyPI. Převod trénovacího obrazu přes `ovlab deploy prepare --compression gzip` vytvořil SIF o velikosti 4 609 499 136 B. Místní Apptainer načetl i variantu zstd. SingularityPRO 4.3.1-1.el8 na Leonardu ji odmítl. [Provozní poznámky](HPC_EXECUTION.md) popisují přípravu samostatné cache a připojení vah pro čtení.

Plány sestavily `TrainingPlanner` a `TrainingRunStore` s ověřenými cestami ke vstupům. Příkaz `sbatch` spouštěl přímo trénovací proces OVLABu. V SIF běžel trénink i finalizace bez připojených zdrojů OVLABu. Odeslání Slurm úlohy řídícím CLI se v této sérii neověřovalo.

| A100 | Úlohy | Výsledek ve srovnání s odpovídajícím nepřerušeným během |
| ---: | --- | --- |
| 1 | 404965 | Shodné metriky, adaptér, hlava a výstup |
| 2 | 404949 → 405056 | Stejná shoda po obnově z druhého kroku na jiném uzlu |
| 4 | 405096 | Shodné metriky, adaptér, hlava a výstup |

Samostatný Docker obraz finalizátoru znovu sestavil z úplné kopie podkladů jednoho běhu stejný `checkpoint.json`. Kontrolní součet ověřuje i inventář publikovaných vah. Obrazy pro trénink, inferenci a finalizaci běžely pod UID 10001. V obrazu politiky na RTX 4090 proběhl test Triton INT4 pro délky 3, 287 a 3 se dvěma CUDA grafy, třemi přehráními a bez přechodu na běžnou cestu. Pro nový profil s upraveným dělením jsme znovu sestavili lokální Docker obrazy. Gzip SIF v tabulce patří k předchozí verzi.

## Referenční recept a rozsah testu

Vycházíme z `RECIPE_H3Q_GPTQ.md`, `OVLAB_READINESS.md`, `OVLAB_HANDOFF_INT4.md` a `QUIC_ABLATION_RESULTS.md` v předávacích materiálech EuroHPC. H3-Q je nejlepší ověřená konfigurace QuIC v prozkoumaném rozsahu experimentů. Do výběru vstoupily Spatial, Object a LIBERO-10. Nezávislé potvrzení poskytuje Goal. Na Object dosáhla nejlepší varianta LoRA v souhrnu o 1,4 procentního bodu vyšší úspěšnosti. Tato čísla pocházejí z předchozí studie. MoE do této kvalifikace nevstupuje.

- Vývojový plugin `ovlab-plugin-openvla-quic` přidává v `c972e35` šablonu `plugin://openvla-quic/train/h3-q.yaml`. Příklad `examples/h3-q-train.yaml` vybírá LIBERO-10. Původní série používala podporu `7276a3c`.
- Při tréninku zachovává `openvla-quic@8ee913f` režim výpočtu složených matic i při přepočtu v jiném vlákně autogradu. Tři soubory v `scripts/leonardo` odpovídají kontrolním součtům původního trenéru.
- V exportovaném adaptéru jsme proti archivu B1-ALLM ověřili celý manifest 423 projekcí včetně pořadí a konfigurací. Jde o 196 projekcí obrazu, 3 projekce propojující obraz s jazykem a 224 jazykových projekcí. QP2-N8 má 1 684 216 parametrů. Hlava s horizontem 8, sedmi souřadnicemi a šířkou 512 má 2 126 392 parametrů. Trénuje se maskovaná L1 s AdamW, nulovým weight decay, společným clippingem 1, BF16, gradient checkpointingem, matematickou SDPA a seedem 7.
- Plný profil používá 10 000 kroků, warmup 500 a kosinový pokles z 0,0003 na 0,00003. Akumuluje dvě globální dávky po osmi. Obnovu ukládá po 250 krocích nebo 20 minutách. Před tréninkem a na konci používá celou validaci. V krocích 500 až 9 500 po 500 krocích vyhodnocuje každý desátý vzorek od indexu 0, celkem 1 135 vzorků ve 142 dávkách. V krocích 2 500, 5 000 a 7 500 ukládá trvalé exporty adaptéru a hlavy do `milestones/step-NNNNNNN/payload`. Rotace stavů pro obnovu je nemaže.
- Test zkrátil warmup na jeden krok a ukládal stav po dvou krocích. Záznamy 1, 4, 5 a 11 z prvního shardu daly tři trénovací a jednu validační epizodu. Při výběru nejvýše 16 začátků na epizodu s krokem 5 vzniklo 48 trénovacích a 16 validačních vzorků. Budoucí akce v chunku zůstávají sousední. Normalizace q01/q99 je odvozena jen z trénovacích epizod.

## GPTQ na RTX 4090

Vývojový plugin od `5af576d` obsahuje `examples/h3-q-gptq.yaml`. Plán propojuje PEFT a kalibraci přes `checkpoint_from`, používá 256 trénovacích snímků se seedem 0 a asymetrickou INT4 s velikostí skupiny 128. BF16 i q4gc mají na LIBERO-10 deset úloh po 50 počátečních stavech, limit 520 kroků a provádějí všech osm akcí z jednoho volání. Konfigurace prošla plánovačem. Plné běhy a rollouty se v rámci této kontroly nespouštěly. Před spuštěním rolloutů je třeba samostatně ověřit konečnost hodnot, bitovou shodu akcí po načtení a validační L1 nejvýše 1,1násobku původní BF16. Plánovač tuto kontrolu kvality neprovádí.

Lokální kontrola po aktualizaci upstreamů použila existující GPTQ artefakt ze čtyř kalibračních vzorků a čtyři uložené vstupy. Ve všech třech režimech se všech 224 hodnot FP32 bitově shodovalo s uloženou referencí. Oba režimy s uložením v INT4 pokryly všech 436 cílových vrstev bez výjimek. Hustá reference rekonstruuje stejnou INT4 mřížku do BF16. Porovnání s původním nekvantovaným modelem je samostatný experiment.

| Režim | Po zahřátí | Maximum při načítání | Medián na chunk |
| --- | ---: | ---: | ---: |
| q4g · hustá rekonstrukce | 15,17 GB | 15,78 GB | 108,3 ms |
| q4gd · Triton | 4,43 GB | 15,64 GB | 169,3 ms |
| q4gc · Triton a CUDA Graphs | 4,79 GB | 15,64 GB | 104,4 ms |

Údaje o paměti vycházejí z alokátoru PyTorch. Po zahřátí jsme čtyřikrát změřili průchod čtyřmi vstupy. Tabulka uvádí medián času na jeden chunk. Slouží jako lokální kontrola. Načtení zatím potřebuje dostatek paměti na hustý model.

Po opravě identity poskytovatele jsme znovu načetli lokální čtyřvzorkovou kalibraci jako q4g a q4gc. Oba deskriptory uvádějí `openvla-quic@8ee913f` a rozlišují režim inference. Akce na čtyřech vstupech se bitově shodovaly s původním výstupem. Stejný obraz po dvou nezávislých resetech se seedem 7 dal v obou režimech bitově shodné akce i po převodu do LIBERO přes `openvla-to-libero-v1`.

## Archivní GPTQ na A100

Úloha 406228 načetla původní adaptér B1-ALLM, akční hlavu a GPTQ váhy v původním obrazu `openvla-quic-bnb.sif` s PyTorch 2.2.0 na A100-SXM-64GB. Po sloučení 423 adaptérů se shodovaly uložené normy všech 436 cílových vrstev. Starý formát neobsahuje otisky jednotlivých sloučených matic. Ty jsme vytvořili až při načtení po kontrole archivních souborů.

Na prvních 100 validačních dávkách po osmi se pro obě varianty přesně shodoval celý archivní záznam validace včetně počtu 6 344 platných akcí a 44 408 souřadnic. Sloučený model BF16 měl L1 **0,1524976981349774**, hustě rekonstruovaný GPTQ **0,15328466061149024**. Na čtyřech samostatných vstupech se mezi třemi režimy GPTQ shodovalo všech 224 hodnot FP32 po jednotlivých bajtech.

| Režim | Po zahřátí | Špička při aplikaci vah a inferenci | Medián na chunk |
| --- | ---: | ---: | ---: |
| q4g · hustá rekonstrukce | 15,15 GB | 15,76 GB | 55,1 ms |
| q4gd · Triton | 4,41 GB | 15,33 GB | 102,9 ms |
| q4gc · Triton a CUDA Graphs | 4,74 GB | 15,33 GB | 76,0 ms |

Každý údaj o latenci vychází ze tří synchronizovaných průchodů čtyřmi vstupy různých délek po zahřátí. PyTorch měřil alokované bajty, 1 GB = 10⁹ B. Grafy se uplatnily jen pro některé tvary vstupů. Zaznamenali jsme 67 grafů, 304 přehrání a 256 přímých volání bloků. Naměřené hodnoty nelze přímo srovnávat s měřením na jediném tvaru vstupu.

### Nová kalibrace GPTQ v původním obrazu

Úloha 406222 znovu spočítala GPTQ ze stejného adaptéru B1-ALLM a 256 ověřených vstupů z původních NPZ. Modul `quantization-standard` kalibroval asymetrické INT4 po skupinách 128 s topologií dodanou pluginem OpenVLA-QuIC. Samotná kalibrace 335 skupin vstupů trvala 1 757,4 s. Celá úloha trvala 36 minut a 13 sekund.

Na GPU jsme ověřili normy sloučených matic. Na CPU jsme porovnali datový typ, tvar a všechny bajty 1 308 tenzorů kódů, měřítek a nulových bodů. Všech 436 vrstev se shoduje včetně všech původně uložených vlastností. Oba soubory `weights.safetensors` mají shodný SHA-256 `54dc50d2dfcdaa65cfddfcdb3574f09cb568125a01299f17d5aef5795fc69c40`. Manifest OVLABu navíc obsahuje otisky sloučených matic, zdroj adaptéru a jmenný seznam skupin vstupů.

Nová kalibrace reprodukovala celý validační záznam q4g včetně L1 0,15328466061149024 a shodných 224 souřadnic ze čtyř kontrolních vstupů. Úloha 408304 načetla nový artefakt přes poskytovatele OVLABu v režimu q4gc. Všech 436 vrstev použilo Triton. Po zapnutí CUDA Graphs se opět bitově shodovalo všech 224 kontrolních hodnot FP32 s hustou rekonstrukcí původního GPTQ.

V samostatném pilotu 408304 model uspěl ve všech čtyřech epizodách LIBERO-10. Pro úlohy 0 a 1 jsme použili vždy počáteční stavy 0 a 1. Ověřili jsme všech 129 vrácených sekvencí po osmi akcích. U obou epizod úlohy 0 máme přímé srovnání s pilotem 406762. Bajty akcí a posloupnosti otisků obrazů se přesně shodují s archivními q4g i q4gc. Tyto čtyři epizody se nezapočítávají do hlavního srovnání 500 párů.

### Opakování kalibrace na upstreamu `b931089`

Úloha 410121 na A100 znovu spočítala GPTQ ze všech 256 vstupů. Použila plugin `81282d5` a zdroje `openvla-quic@b931089` připojené pro čtení v původním obrazu `openvla-quic-bnb.sif`. Před sloučením vah ověřila režim všech 423 operátorů. Kalibrace trvala 1 755,9 s, celá úloha 35 minut a 10 sekund.

Všech 1 308 tenzorů ve 436 vrstvách i SHA-256 souboru vah se shodují s archivem. S předchozí kalibrací OVLABu 406222 na `8ee913f` se navíc shodují všechny bajty manifestu a 224 kontrolních souřadnic FP32. Opět vyšla validační L1 0,15328466061149024. Ověření se týká asymetrického GPTQ INT4 se skupinami po 128 a původního adaptéru B1-ALLM.

### Vazba operátorů na adaptér

Upstream `openvla-quic@b931089` umožňuje při načítání navázat režim výpočtu přímo na operátory adaptéru. OVLAB používá vlastní načítání kvůli ověření identity a práci s kvantovanými vahami. Plugin `81282d5` proto provede tuto vazbu hned po načtení adaptéru, před sloučením a aplikací kvantizace. Trénink a rollouty spuštěné se starší revizí pokračují s původními zdroji.

Na RTX 4090 jsme nastavili volajícímu režim `implicit-c2` a přímo zavolali `model.predict_action` bez obalu politiky. Všech 423 operátorů mělo režim `explicit-blockdiag-v1` uložený v adaptéru H3-Q. Všech 224 souřadnic se bitově shodovalo s historickým nesloučeným BF16. Po aplikaci lokální čtyřvzorkové kalibrace jsme porovnali i q4g a q4gc mezi oběma revizemi. Změnily se identifikátory poskytovatele, výstupy a akce po resetu se shodují po bajtech. Validace profilu a plán CLI se shodují s předchozí revizí.

Na A100 ověřila úloha 408605 shodu přímého volání BF16 s voláním přes politiku a načtení nově kalibrovaného q4gc. Obě politiky uspěly ve čtyřech párových epizodách. Se starší revizí můžeme porovnat dvě epizody BF16 z úlohy 406762 a čtyři epizody q4gc z úlohy 408304. U všech šesti se shodují bajty akcí a posloupnosti otisků pozorování. Toto srovnání měří vliv změny zdrojového kódu pro každou politiku samostatně.

### Rozdíl mezi RTX 4090 a A100

U nesloučeného BF16 jsme porovnali přímo `model.predict_action` na čtyřech stejných vstupech na RTX 4090 a na A100 v úloze 408701. Obě prostředí používala `openvla-quic@b931089`, stejný adaptér, CUDA 12.1 a cuDNN 8902. Lokální PyTorch uvádí verzi `2.2.0+cu121`, původní SIF `2.2.0`. Shodují se otisky tokenů, masek a obrazových tenzorů po zpracování. Na každé platformě jsme reprodukovali její předchozí výstup. **Mezi platformami se výstupy bitově liší.**

| SDPA | Rozdílné hodnoty FP32 z 224 | Největší absolutní rozdíl | Průměrný absolutní rozdíl |
| --- | ---: | ---: | ---: |
| Automatická volba i vynucený Flash | 209 | 0,004537 | 0,000854 |
| Matematický výpočet | 208 | 0,003811 | 0,000745 |
| Paměťově úsporný výpočet | 210 | 0,003728 | 0,000830 |

Profiler na prvním vstupu zaznamenal u automatické volby na obou GPU Flash Attention. Automatickou volbu i matematický výpočet jsme vyzkoušeli se zapnutým i vypnutým `torch.use_deterministic_algorithms`. Změna tohoto nastavení v rámci jedné platformy výstupy nezměnila. Samotný výběr SDPA tedy k dosažení bitové shody mezi prostředími nestačil. Test neizoloval konkrétní operaci způsobující rozdíl. Shodu kvantizace s archivem posuzujeme na stejné platformě A100.

## Od checkpointu PEFT po QAT

Pro kontrolu návaznosti jsme vybrali hotový čtyřkrokový checkpoint z první série se standardním rozdělením OVLABu. Trénovací plánovač předal identitu finalizovaného výsledku dalšímu kroku. Úlohy spouštěly trénovací proces a finalizaci OVLABu ve Slurmu odděleně. Kompletní plán s `checkpoint_from` prošel příkazem `experiment plan`. Vzdálené odeslání celého grafu jediným příkazem CLI tato zkouška nepokrývá.

PTQ v úloze 406457 kalibrovalo všech 436 vrstev na dvou snímcích z epizody 2. Oba běhy QAT vycházely ze stejného PTQ. Používaly epizody 0 a 3 pro trénink a epizodu 1 pro validaci. Upravovaly pouze `language_model.model.layers.31.mlp.down_proj` s pevným měřítkem a nulovým bodem, LR 0,0001 a maskovanou L1 na osmiprvkových oknech.

| Úloha | Kroky QAT | Validační okna | Počáteční L1 | Nejlepší L1 | Vybraný krok |
| --- | ---: | ---: | ---: | ---: | ---: |
| 406854 | 4 | 4 | 0,248694 | 0,248694 | 0 |
| 406959 | 100 | 16 | 0,340573 | 0,292530 | 100 |

Čtyřkrokový běh správně ponechal původní váhy PTQ. Delší běh se zastavil po kroku 50, obnovil se a zapsal všech 100 kroků bez mezer a duplicit. Všechny normy gradientů byly konečné a nenulové. Úloha 407348 porovnala všech 1 308 tenzorů s PTQ a zjistila změnu 2 162 287 čtyřbitových kódů v jediné cílové matici. Zbylých 1 307 tenzorů bylo bitově shodných. Ztráty porovnáváme pouze uvnitř řádku, protože validační sady mají jiný rozsah.

Kontrolní úloha 407941 zopakovala 100 kroků bez přerušení na jiném uzlu. Všech 100 záznamů se po vynechání časových razítek a špiček alokace shodovalo s obnoveným během 406959. Porovnávali jsme i výběr vzorků, normy, clipping, průběh validace a otisky dosud nejlepších vah. Oba běhy publikovaly stejný identifikátor checkpointu a shodné SHA-256 manifestu i souboru kvantovaných vah.

## Párové piloty LIBERO-10

Použili jsme adaptér LIBERO, poskytovatele politiky a párovou metriku OVLABu. Testovací skripty spojily kontejnery simulátoru a politiky. Úloha 0 měla dva počáteční stavy s indexy 0 a 1, seed 7, deset kroků ustálení, limit 520 kroků a osm akcí na volání. Metrika ověřila shodu plánu a identit resetů. Zvlášť jsme zkontrolovali všechny uložené akce, jejich tvar, rozsah, konečnost a otisky obrazů před každým voláním.

| Úloha | Politika | Kroky v epizodách | Úspěchy |
| --- | --- | --- | ---: |
| 406762 | Archivní BF16 bez sloučení | 265, 262 | 2/2 |
| 406762 | Archivní q4g i q4gc | 273, 263 u obou | Každá 2/2 |
| 406896 | Krátký PEFT, PTQ i čtyřkrokové QAT | 520, 520 u všech | Každá 0/2 |
| 407348 | Stokrokové QAT | 520, 520 | 0/2 |

Archivní q4g a q4gc se v obou trajektoriích bitově shodovaly ve všech akcích i pozorovaných obrazech. U starého formátu se kvantované váhy aplikovaly až po ověření základního deskriptoru. Pro rozlišení variant jsou nutné také otisky vah a režim inference. U nových artefaktů je součástí deskriptoru přímo otisk manifestu kvantizace.

U krátkého modelu byly trajektorie PTQ a čtyřkrokového QAT totožné. Po 100 krocích QAT se u obou počátečních stavů změnily akce i následné obrazy. Dvě epizody na jediné úloze slouží ke kontrole integrace. Neposkytují podklad pro závěr o úspěšnosti na LIBERO-10.

### Reprodukce statistického vyhodnocení

Původní studie hodnotí neinferioritu pomocí párového Waldova intervalu. Pro porovnání dvou kompletních zapečetěných běhů lze v OVLABu přidat k `eval compare` volbu `--noninferiority-margin 0.05`. [Metrický modul](../modules/metrics-standard/METHODS.md#paired-noninferiority) vedle bootstrapu a McNemarova testu ověří, zda je dolní mez 95% intervalu pro rozdíl úspěšností varianty a reference přísně nad −5 procentními body.

Z archivního reportu `quic-b/reports/20261214T152332Z/report.json` jsme znovu spočítali statistiky ze souhrnných párových počtů. U všech 787 porovnání politik a 35 porovnání nasazení se přesně shodoval rozdíl úspěšností, obě meze intervalu i výsledek číselné kontroly prahu. U 20 porovnání s nulovým rozptylem původní report vydal verdikt. OVLAB zde zachová výsledek kontroly prahu a vrátí `noninferior: null`. Pro zbývajících 802 porovnání se shodují i verdikty. P-hodnota McNemarova testu se kvůli odlišnému výpočtu binomického součtu lišila nanejvýš o 9,23 × 10⁻¹⁴.

Například u archivního H3-Q na LIBERO-10 uspělo jen BF16 v 39 párech a jen q4g v 37 párech z 500. Rozdíl byl −0,4 procentního bodu s intervalem od −3,82 do +3,02. Tyto počty patří k původní studii.

## Odeslané delší experimenty

Z běžící úlohy 406869 jsme proti archivu ověřili rozdělení 379 epizod, celý záznam normalizace, všech 423 konfigurací projekcí podle názvu a počet parametrů. Pracovní `target-manifest.json` uvádí projekce v pořadí výběru. Export adaptéru je řadí podle průchodu modelem. Pořadí těchto dvou seznamů se liší, každý záznam se podle názvu přesně shoduje.

### Prvních 100 párů LIBERO-10

Úloha 407026 porovnala archivní nesloučené BF16 s q4gc z kalibrace 406222. Ověřili jsme všech 100 dvojic počátečních stavů včetně shody prvních obrazů a všech 7 333 sekvencí akcí včetně jejich otisků. Každá úloha použila 50 stavů.

| Úloha | Úspěchy BF16 | Úspěchy q4gc |
| --- | ---: | ---: |
| 0 | 44 | 46 |
| 1 | 50 | 46 |
| Celkem | 94 | 92 |

V 89 párech uspěly obě politiky, v pěti jen BF16, ve třech jen q4gc a ve třech obě selhaly. Jde o první dvě úlohy v pořadí LIBERO-10. Závěr o neinferioritě vyžaduje všech 500 plánovaných párů.

### Navazující výpočty

- Pole 407032 zpracovává čtyři další části po 100 párech. Úloha 407196 ověří úplnost, vstupní stavy a akční sekvence pro 10 úloh po 50 stavech. Spočítá přesný McNemarův test a 95% interval rozdílu úspěšností pomocí 10 000 bootstrapových výběrů stratifikovaných podle úlohy.
- Úloha 407854 po dokončení 407196 zopakuje kontrolu všech párů a doplní párový Waldův interval s mezí neinferiority 5 procentních bodů. Zkontroluje, že ostatní výsledky zůstaly beze změny.
- Samostatnou reprodukci tréninku z 32 shardů na jedné A100 tvoří úlohy 406869, 406871, 406874, 406877, 406878 a 407904. Navazují po úspěšném ukončení předchozího segmentu. První kroky trvaly přibližně 10 sekund, proto jsme přidali rezervní šestý segment. Po dosažení cíle další segment ihned skončí. Kontrola porovnává na každém kroku vzorky, LR, ztrátu a normu gradientu v archivní přesnosti šesti desetinných míst. V termínech mezivalidace porovná ztrátu i počty prvků. V termínech exportu a na konci porovná všechny tenzory adaptéru a hlavy. Při rozdílu zastaví návazné výpočty.

Z úlohy 406869 jsme po dokončení vstupní validace na 1 419 dávkách nezávisle zkontrolovali prvních 800 skutečných kroků. Souhlasí všech 12 800 dvojic ID epizody a časového kroku, indexy, přesné hodnoty LR a trénovací L1 i normy gradientů na šest desetinných míst. Kontrola zahrnuje zahřívání i prvních 300 kroků kosinového poklesu LR. V kroku 800 vyšla trénovací L1 0,14461828023195267 při LR 0,0002993361918435765 a normě 0,618514. První mezivalidace v kroku 500 přesně reprodukovala archivní L1 0,18044948283752188 na 142 dávkách s 8 986 platnými akcemi a 62 902 souřadnicemi.

Odeslané úlohy evidujeme v měřeních odděleně od dokončených kontrol. Plný párový experiment používá archivní adaptér. Výsledek nového tréninku na 10 000 kroků ani dlouhé QAT do něj nevstupují.
