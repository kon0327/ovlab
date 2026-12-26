# H3-Q v OVLABu na Leonardu a RTX 4090

26. 12. 2026 · [Naměřená data a otisky](measurements/leonardo-h3q-20261226.json) · [Spuštění s vývojovým registrem](QUIC_ACTION_CHUNKS.md)

**Při stejném počtu GPU se trénink po obnově shodoval bit po bitu s nepřerušeným během.** Ověřili jsme čtyři kroky AdamW na skutečných vahách OpenVLA-7B a čtyřech demonstracích LIBERO-10. Test měří reprodukovatelnost tréninku. Úspěšnost v simulátoru z něj nelze odvodit.

## Kterou verzi použít

Pro reprodukci receptu vyberte lokální vývojový registr. Potřebujete OVLAB se sadou SDK od `3f1f6ef`, sdílenou podporu OpenVLA `923bc65` a plugin `ovlab-plugin-openvla-quic` na `ca0b6e9`. Při současné instalaci více variant OpenVLA zvolte stejnou revizi sdílené podpory pro všechny. Tyto změny zatím nejsou v publikovaném registru. Před spuštěním sestavte nové obrazy přes `./ovlab plugin build openvla-quic`.

## Shoda dat s původním trenérem

Na stejných čtyřech záznamech TFDS jsme porovnali přípravu NPZ z upstreamu a přímé indexování RLDS v OVLABu. Při stejném seedu 42 vybral původní trenér pro validaci epizodu 0 a výchozí algoritmus OVLABu epizodu 1. I po ručním sjednocení rozdělení se normalizované akce lišily u všech 64 vzorků. Největší rozdíl byl 2,38 × 10⁻⁷.

H3-Q nyní seskupuje epizody podle první instrukce. Uvnitř skupiny je řadí podle SHA-256 z `seed:episode_id`. Čísla řádků v trénovacím indexu určuje lexikografické pořadí ID a původní časový krok. Kvantily se počítají v FP64 z trénovacích akcí a samotné cíle se normalizují v FP32. PTQ používá stejný výběr a přebírá uložené statistiky. Jde o volitelné nastavení. Dosavadní profily beze změny používají původní pravidla OVLABu.

Výsledkem je shoda rozdělení, statistik a všech bajtů vstupních tokenů, obrazových tenzorů, akcí a masek pro **48 trénovacích a 16 validačních vzorků**. Ověření proběhlo i v novém trénovacím Docker obrazu. Test `tests/test_h3_q_inputs.py` v pluginu používá generované epizody včetně neúplných koncových oken.

Na Leonardu jsme tento upravený profil zopakovali na dvou A100 se zdroji připojenými pro čtení. Nepřerušená úloha 405314 běžela na lrdn0040. Úloha 405311 na lrdn3046 uložila stav po druhém kroku. Úloha 405321 na lrdn0090 dokončila trénink. Kontrola 405326 potvrdila bitovou shodu všech čtyř porovnávaných stavů, exportu i výstupu po načtení. Trénovací L1 klesla z 0,5426 na 0,3654. Na jedné validační dávce byla po čtyřech krocích L1 rovna 0,3502.

Čtyři demonstrace jsme pro test uložili do jediného shardu. Jejich TFDS ID se tím změnila. Pro reprodukci studie ještě zbývá porovnat originální shardy s archivním NPZ manifestem, pořadí všech trénovacích snímků, validační pořadí a 256 kalibračních vstupů. U streamované validace OVLAB zachovává pořadí zdroje.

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
- Upstreamy jsou `openvla-quic@8ee913f` a `quic-peft-vla@7aa4904`. První revize zachovává režim výpočtu složených matic i při přepočtu v jiném vlákně autogradu. Tři soubory v `scripts/leonardo` odpovídají kontrolním součtům původního trenéru.
- S archivním adaptérem B1-ALLM se přesně shoduje celý manifest 423 projekcí včetně pořadí a konfigurací. Jde o 196 projekcí obrazu, 3 projekce propojující obraz s jazykem a 224 jazykových projekcí. QP2-N8 má 1 684 216 parametrů. Hlava s horizontem 8, sedmi souřadnicemi a šířkou 512 má 2 126 392 parametrů. Trénuje se maskovaná L1 s AdamW, nulovým weight decay, společným clippingem 1, BF16, gradient checkpointingem, matematickou SDPA a seedem 7.
- Plný profil používá 10 000 kroků, warmup 500 a kosinový pokles z 0,0003 na 0,00003. Akumuluje dvě globální dávky po osmi. Obnovu ukládá po 250 krocích nebo 20 minutách. Validuje před tréninkem a na konci. Původní mezivalidace po 500 krocích a trvalé milníky 2 500, 5 000 a 7 500 nejsou součástí tohoto profilu.
- Test zkrátil warmup na jeden krok a ukládal stav po dvou krocích. Záznamy 1, 4, 5 a 11 z prvního shardu daly tři trénovací a jednu validační epizodu. Při výběru nejvýše 16 začátků na epizodu s krokem 5 vzniklo 48 trénovacích a 16 validačních vzorků. Budoucí akce v chunku zůstávají sousední. Normalizace q01/q99 je odvozena jen z trénovacích epizod.

## GPTQ na RTX 4090

Vývojový plugin od `5af576d` obsahuje `examples/h3-q-gptq.yaml`. Plán propojuje PEFT a kalibraci přes `checkpoint_from`, používá 256 trénovacích snímků se seedem 0 a asymetrickou INT4 s velikostí skupiny 128. BF16 i q4gc mají na LIBERO-10 deset úloh po 50 počátečních stavech, limit 520 kroků a provádějí všech osm akcí z jednoho volání. Konfigurace prošla plánovačem. Plné běhy a rollouty se v rámci této kontroly nespouštěly. Před spuštěním rolloutů je třeba samostatně ověřit konečnost hodnot, bitovou shodu akcí po načtení a validační L1 nejvýše 1,1násobku původní BF16. Plánovač tuto kontrolu kvality neprovádí.

Lokální kontrola po aktualizaci upstreamů použila existující GPTQ artefakt ze čtyř kalibračních vzorků a čtyři uložené vstupy. Ve všech třech režimech se všech 224 hodnot FP32 bitově shodovalo s uloženou referencí. Oba režimy s uložením v INT4 pokryly všech 436 cílových vrstev bez výjimek. Hustá reference rekonstruuje stejnou INT4 mřížku do BF16. Porovnání s původním nekvantovaným modelem je samostatný experiment.

| Režim | Po zahřátí | Maximum při načítání | Medián na chunk |
| --- | ---: | ---: | ---: |
| q4g · hustá rekonstrukce | 15,17 GB | 15,78 GB | 108,3 ms |
| q4gd · Triton | 4,43 GB | 15,64 GB | 169,3 ms |
| q4gc · Triton a CUDA Graphs | 4,79 GB | 15,64 GB | 104,4 ms |

Údaje o paměti vycházejí z alokátoru PyTorch. Po zahřátí jsme čtyřikrát změřili průchod čtyřmi vstupy. Tabulka uvádí medián času na jeden chunk. Slouží jako lokální kontrola. Načtení zatím potřebuje dostatek paměti na hustý model. Před nasazením původní kalibrace je nutné na A100 ověřit konkrétní obraz, numeriku knihoven, otisky sloučených vah a shodu akcí.
