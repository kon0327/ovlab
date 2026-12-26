# Revize tréninku, kvantizace a evaluace OVLABu

12. 12. 2026 · OVLAB `5751927`, OpenVLA support `0e38c20`, QuIC plugin `9a4f3af`, OpenVLA plugin `992af4b`, LIBERO `6f77bac`. Revize pokrývá [původní plán](TRAINING_QUANTIZATION_EVALUATION_PLAN.md), [kvantizační moduly](QUANTIZATION_MODULES_PLAN.md), požadavky F1–F5 z Cineca a podklad GPTQ/QAT z QuIC‑WC. Vztahuje se k lokálním vývojovým checkoutům. Výchozí registr má starší piny.

## H3-Q · 26. 12. 2026

[Kvalifikace na Leonardu a RTX 4090](H3_Q_QUALIFICATION.md) navazuje na body 2 a 3 v pořadí kvalifikace. Obsahuje porovnání původních 32 shardů s NPZ, mezivalidaci a trvalé exporty, obnovu na dvou A100, audit změněných INT4 kódů po QAT a párové piloty. [Měření](measurements/leonardo-h3q-parity-20261226.json) oddělují dokončené kontroly od dlouhých úloh ve Slurmu.

## Fáze 6 · Orchestrace · 15. 12. 2026

### Obnova workflow a rozdělení práce

[CLI](../code/apps/benchctl/CLI_README.md#resume-a-workflow-and-distribute-evaluation) odděluje paralelní fáze grafu (`execution.max_workers`), výběr zařízení (`--gpu-pool`) a počet replik pro jednu evaluaci (`--rollout-workers`). Hostitelská vrstva OVLABu spravuje přidělení zařízení, služby a procesy. Benchmark plugin překládá zvolenou GPU do vlastního nastavení rendereru. Runner nadále určuje jednotky, kontroluje jejich integritu a skládá jeden kanonický výsledek.

* `ovlab run --plan --resume ID` zobrazí ověřené a zbývající fáze i navazující tréninky. `ovlab run --resume ID` pracuje pod zámkem se snímkem původního grafu. Kontroluje jeho SHA‑256, uložené výstupy, závislosti a vazby checkpointů. Samostatný záznam každé fáze umožňuje po pádu dokončit chybějící report. Při nejednoznačném vlastnictví hotového výsledku se obnova zastaví. Starší experimenty bez otisku plánu lze ověřovat, automatickou obnovu nepodporují.
* Periodický trénink obnovuje původní běh. Změna přidělených GPU je povolena při stejném počtu zařízení a shodě ostatních parametrů. Při evaluaci lze změnit počet workerů při zachování velikosti a hranic bloků. Distribuce vyžaduje samostatné persistentní služby přes TCP a režim `stop_run`. Compose podporuje výběr GPU pro jednu evaluaci.
* [Slurm adaptér](HPC_EXECUTION.md#bounded-slurm-chains) podporuje nový graf i pokračování přes `slurm submit --resume`. Před prací rezervuje jediného následníka přes `afterany`. Při přerušení předá žádost o uložení periodickému trenéru přes sdílený adresář, jedinečný token a obecný callback SDK. Průběh, STOP, omezení délky řetězu a ochranu před souběžným spuštěním spravuje host.

### Ověření orchestrace na RTX 4090

Ve [zkoušce se dvěma CPU službami](../code/tests/integration/test_cpu_extension_examples.py) se sériová a paralelní evaluace shodovaly ve vědeckém otisku a ve výsledcích epizod po odečtení času. Při změně počtu workerů ze dvou na jednoho se dopočítal jediný chybějící blok. [Simulovaný Slurm](../code/tests/unit/test_workflow_slurm.py) ověřil oba signály, předem podaného následníka, náhlé ukončení procesu, STOP, limit a zrušení nepotřebného jobu. Integrační test skutečně spustil vygenerovaný batch skript, poslal SIGUSR1 během evaluace a bez původního YAML dokončil graf v dalším procesu. Lokální GPU test ověřil, že druhý proces s UUID nezíská kartu rezervovanou přes index 0.

Pilot s QuIC‑PEFT na RTX 4090 použil stejný adaptér a čtyři resety LIBERO‑10 z fáze 5, seed 42, deset stabilizačních kroků, limit 16 akcí a softwarové EGL přes llvmpipe. Tentokrát šlo o persistentní TCP službu a jeden rollout worker. Po první epizodě obdržel řídicí proces SIGINT, skončil s kódem 130 a zanechal ověřitelný blok. Obnova ponechala jeho čas zápisu beze změny, dokončila tři epizody a prošla `--verify`. Při prvním pokusu narušil výpis simulátoru JSON odpověď. Po oddělení diagnostiky jsme převzali publikovaný výsledek bez nové inference a celý test ještě zopakovali v čistém adresáři.

U běhu `phase6-rtx-peft_2026-12-15_15-24-43_98d0b4be` se proti `phase5-peft-1e71045d6f4b` podle úlohy, indexu resetu a seedu shodovaly SHA‑256 všech 416 polí v souborech NPY. Jde o 8 predikovaných chunků, 16 polí mezí akcí, 64 požadovaných a 64 aplikovaných akcí a 272 polí signálů. Časy, ID a metadata nasazení se liší. Podklady zůstaly lokálně v `runs/orchestration-phase6/`. Výsledek dokládá reprodukovatelnost krátkého pilotu, úspěšnost na plném horizontu je otevřená.

Široké kolo zahrnulo 1 933 testů. Při prvním průchodu uspělo 1 921, deset selhalo a dva byly přeskočeny. Šest selhání způsobila starší instalace QuIC‑PEFT v prostředí, čtyři souvisela s testovacími náhradami CLI a Dockeru, rozšířením metadat a sdílenou cache importů dočasných pluginů. Závěrečný výběr se zdroji `external/quic-peft-vla/src` a `external/openvla-quic` předřazenými v `PYTHONPATH` zahrnoval všechny původně neúspěšné testy. Prošlo 226 testů, oba přeskočené jsme samostatně ověřili s lokálním pluginem LIBERO a se zapnutým manuálním testem LIBERO‑Spatial s deterministickou testovací politikou. Produkční piny ani nainstalované balíčky se nezměnily.

### Leonardo Booster · 16. 12. 2026

[Kvalifikace orchestrace](HPC_EXECUTION.md#leonardo-orchestration-checks) s OVLABem `f49910f` proběhla v samostatném adresáři se stávajícími obrazy připojenými pouze pro čtení.

* **Dvě A100 a obnova DDP.** Joby `85754` a `85756` ověřily výhradní rezervaci obou zařízení a přechod mezi dvěma uzly po čtvrtém kroku. U syntetického tréninku se bitově shodovaly metriky všech osmi kroků i finální váhy. V šestém kroku jsme porovnali i stav optimalizátoru, generátorů náhodných čísel obou ranků a pozici v datech.
* **Signál plánovače a obnova grafu.** Při čekání před první CPU epizodou převzal job `86485` signál SIGUSR1 a skončil očekávaným kódem 75. Následník `86533` provedl tři epizody. Po doplnění Matplotlibu do soukromého prostředí dokončil job `86866` publikaci nad stejným během. Místní `ovlab run --verify` potvrdilo integritu všech 57 kontrolovaných souborů.
* **OpenVLA a LIBERO na dvou A100.** Job `87134` uložil čtyři epizody se sloučenou LoRA v BF16. Každý worker měl vlastní službu a hardwarové EGL na příslušné GPU. Skutečný SIGUSR1 přerušil sestavení výsledku. Job `87565` po `slurm submit --resume` na stejném uzlu znovu načetl obě služby a dokončil sestavení a report ze čtyř původních bloků. Kontrola potvrdila integritu 342 souborů a bitovou shodu všech 304 polí NPY s původními bloky. U dvou resetů společných s referencí `66767906` se shodovalo všech 152 porovnaných polí NPY za prvních osm akcí. Krátký horizont slouží ke kontrole reprodukovatelnosti.

Test použil vlastní spouštěcí skript pro nativní TCP a rozhraní OVLABu pro správu kontejnerů. Trénink OpenVLA přes DDP, pád jednotlivého ranku a nové produkční obrazy vyžadují samostatnou kvalifikaci. Ovládání v editoru a vzdálený přenos experimentů zůstávají v [plánu Studia](WORKFLOW_STUDIO_PLAN.md).

## Fáze 5 · Rollouty a párová statistika · 15. 12. 2026

OVLAB `4487bfc` a `fae5be6` doplňují obnovu a vyhodnocení podle původní tabulky modularity níže. Runner ukládá čas epizody z jediných monotónních hodin a při sestavení znovu kontroluje SHA‑256 každého manifestu. Dříve mohl rozdíl krajních časů událostí kombinovat simulátor a UTC. Starší stopy čteme přes dvojici UTC časů začátku a konce epizody. Archivní soubory zůstaly beze změny.

[Integrační test obnovy](../code/tests/integration/test_rollout_recovery.py) provedl stejný plán šesti epizod ve čtyřech blocích sériově a se dvěma souběžnými procesy na CPU. Po pádu procesu během zápisu druhého bloku tohoto workeru zůstaly tři platné bloky. Obnova znovu spočítala jen dvě epizody neúplného bloku. ID resetů, seedy, výsledky a všechny bajty souborů pod `tasks/` se shodovaly se sériovým během. Test zahrnuje i odmítnutí neúplné agregace. Jednotkové testy ověřují změnu manifestu během sestavení a různé identity checkpointů.

[CLI](../code/apps/benchctl/CLI_README.md#plan-a-paired-follow-up) kontroluje také skutečné limity kroků a záznamy o resetu. [Standardní metrický modul](../modules/metrics-standard/METHODS.md#planning-a-follow-up-from-a-paired-pilot) nabízí volitelný výpočet velikosti vzorku podle nesouhlasných párů. Náklady se počítají po úlohách z ověřených epizod každé politiky. Pro sestavený běh vyžadují důkaz o CUDA u všech vykonávajících workerů. Rozpočet předpokládá jednu vyhrazenou GPU na worker po dobu epizod. Nezahrnuje načtení modelu, čekání ve frontě, opakování neúspěšných bloků ani sestavení.

### Párový pilot na RTX 4090

QuIC PEFT a odvozený afinní RTN INT4 g128 z fáze 4 běžely postupně na stejné GPU. Použili jsme lokální procesy přes Unix socket, LIBERO‑10 s vykreslováním EGL přes llvmpipe, úlohy 0 a 1, dva resety na úlohu, seed 42, deset stabilizačních kroků a limit 16 akcí. V každé epizodě se provedly dva chunky po osmi akcích. Všechny čtyři páry měly shodné seedy a počáteční stavy. Zkontrolovali jsme i shodu monotónních délek s UTC časy epizod a záznamy `metadata.json`.

Obě politiky ukončily všechny epizody časovým limitem. ΔSR je 0, přesná McNemarova p‑hodnota 1 a interval bootstrapu po úlohách při 10 000 replikacích je [0, 0]. Tato degenerace při nulovém počtu neshod nedokládá ekvivalenci. Plánovač vrátil `insufficient_data`. Při explicitním rozpočtu 100 párů se stejným limitem vychází odhad 0,306 GPU h pro PEFT a 0,299 pro RTN, celkem 0,605 GPU h. Tento krátký pilot nelze přenést na běhy s 520 kroky.

Podklady jsou lokálně v `runs/rollouts-phase5/`. Výpočet nad uloženými běhy lze zopakovat příkazem

```bash
export OVLAB_RUNS_ROOT="$PWD/runs/rollouts-phase5/runs"
./ovlab eval compare phase5-peft-1e71045d6f4b phase5-rtn-b418bbfdfa11 \
  --provider module:metric:metrics-standard/task-success \
  --target-delta 0.05 --power 0.8 --alpha 0.05 --budget-pairs 100 --json
```

Ověření staršího lokálního pilotu GPTQ a QAT pro 160 kroků dalo z tehdejších časů odhad 3,521 GPU h pro 100 párů. U archivního BF16 sestaveného z bloků chybí informace o GPU jednotlivých workerů. Odhad zůstává nedostupný i při znalosti GPU procesu, který výsledky sestavil.

### Orientační velikost navazující studie

Historické počty z `runs/reproducibility-2026-12-09/archived-outcomes.json` slouží pro scénáře. Tyto archivy nemají kompletní otisky resetů nutné pro nové párování v CLI. Pro deset stejně zastoupených úloh, cílový rozdíl 5 procentních bodů, α = 0,05 a sílu 80 % vychází podle [normální aproximace pro McNemarův test](https://pmc.ncbi.nlm.nih.gov/articles/PMC3842849/) následující počty nezávislých párů.

| Historická dvojice | Neshody | Přesnost ±5 p. b. | Doporučený počet pro obě kritéria |
| --- | ---: | ---: | ---: |
| LoRA a QuIC‑PEFT | 163/500 | 510 | 1 030 |
| ASVD a QuIC‑WC | 209/500 | 650 | 1 310 |

Při 50 výchozích stavech na úlohu má standardní mřížka deseti úloh jen 500 různých kombinací úlohy a stavu. Opakování týchž resetů nezajišťuje nezávislé páry. Pro větší studii je nutné rozšířit sadu nezávislých stavů, případně předem zvolit dosažitelný cíl přesnosti a síly.

Širší kolo mělo 639 úspěšných testů. Druhé kolo se sedmi dalšími kontrolami mělo 325 úspěšných testů v dotčených sadách, dohromady 646 různých testů. Běhy byly lokální. Zbývá ověřit distribuci na víc fyzických GPU, jejich UUID, EGL a obnovu mezi alokacemi. Produkční piny se neměnily.

## Fáze 4 · Data a offline srovnání · 15. 12. 2026

OVLAB `36808dc`, OpenVLA support `bd27256`, OpenVLA `4be0eb1` a QuIC `7079d7b` řeší oblast dat a offline srovnání v původní tabulce níže. [SDK](../code/packages/ovlab-policy-sdk/README.md#episode-selection-and-offline-comparisons) sdílí rozdělení epizod, ověření proti plánu, výběr snímků, kontrolu průniků a měření. Čtení RLDS, dekódování akcí a načítání modelů patří integracím. Core páruje úplné výstupy a standardní metrický modul vyhodnocuje i akční chunky s maskou.

- Volitelný `test_fraction` rezervuje v každé skupině samostatné epizody pro test. Validace slouží k výběru checkpointu. Bez tohoto pole zůstává původní dělení a ověřil se i starší manifest `episode-partition-b8852b0f8b482f64c1dac4438044c58f`.
- Kontrola porovnává stabilní ID epizod při shodě otisku surových nebo připravených dat. Hlídá trénink PEFT, fit normalizace, kalibraci PTQ a trénink QAT. Při testu vylučuje také validaci. Identita epizod napříč přípravami závisí na čtečce dat. Starší QuIC PEFT vyžaduje původní ověřený manifest. U sloučené lokální LoRA se evidence přenáší v souboru `episode-usage.json`.
- [Plán H3‑Q](measurements/implementation-sources-20261212.json) (`ovlab-plugin-openvla-quic@9a4f3af/h3-q-workflow.yaml`) prošel s pěti trénovacími uzly se stejným `test_fraction: 0.15` a čtyřmi evaluačními uzly. V této ukázce se šest vybraných epizod dělí na čtyři trénovací, jednu validační a jednu testovací.

### Lokální ověření na RTX 4090

[Opakovatelný smoke test](../code/tests/manual/README.md#quic-offline-holdout-smoke) používá OpenVLA‑7B, jednu úlohu LIBERO‑10 a PyTorch 2.2.0+cu121. Trénink QuIC PEFT se seedem 42, normalizací `train-q99` a `sdpa-math` použil 16 snímků, 2 141 272 trénovatelných parametrů a tři kroky optimizeru. Manifest `episode-partition-0f3220664c0ffcfab831d17f2f4a4aea` byl základem pro výběr testovací epizody. Při testu se změnil krok vzorkování na 1 a použily se zmrazené trénovací statistiky. Pro ověření celé cesty porovnání jsme zvolili afinní RTN INT4 g128 na 436 vrstvách.

| Výstup | Výsledek |
| --- | --- |
| Počátky chunků v testovací epizodě | 0, 8, 249, 254 |
| Platné kroky | 8 + 8 + 6 + 1 z 32 (71,875 %), 161 souřadnic akcí |
| INT4 vůči PEFT ve fyzických jednotkách před převodem gripperu | MAE 0,0202171, RMSE 0,0353230, relativní L2 0,1791565 |
| Velikost tenzorů / souboru vah / vah s manifestem | 3 808 389 184 / 3 808 556 120 / 3 808 722 983 B |
| Cílové váhy | 7 275 659 264 vah, 4,18754 bitu na váhu včetně režie tenzorů |
| Špička alokace PyTorch pro PEFT / INT4 | 15 220 485 120 / 15 204 295 680 B |
| Průměrná latence na vzorek ve třech průchodech pro PEFT / INT4 | 111,27 / 115,29 ms, 172,96 / 156,21 ms, 107,73 / 114,64 ms |

Ve dvou samostatných procesech nad uloženými vstupy byly soubory predikcí každé politiky bajtově shodné. Třetí průchod znovu načetl TFDS a vrátil přesně stejné hodnoty i identity plánu a politik. Výstupy manuálního testu jsou lokálně v `runs/offline-phase4/manual/`. Měření po zahřátí zahrnuje zpracování vstupů a synchronizaci CUDA, načtení modelu proběhlo před měřením. Runtime rekonstruuje husté váhy BF16. Z jedné epizody nelze vyvozovat změnu úspěšnosti ani zrychlení.

Prošlo 452 testů OVLABu včetně samostatného testu HTTP na loopbacku a 84 testů obou pluginů a knihovny podpory. Na lokálním registru prošlo znovu 47 testů checkpointů a QuIC. V této fázi neproběhly nové plné běhy GPTQ, AWQ ani QAT na 7B, ověření v kontejneru či na více GPU A100 ani rollouty. Produkční registr zůstává na starších pinech.

## Fáze 3 · Rozhraní kvantizace a kontrola formátů · 14. 12. 2026

OVLAB `fb7d6b8`, OpenVLA `bc819e2` a QuIC `9f66406` řeší oblast kvantizace v tabulce modularity. [SDK](../code/packages/ovlab-policy-sdk/README.md#quantization-providers) definuje čtyři verzované protokoly pro sedm standardních providerů. Nové plány vyžadují protokol a obsahují popis uložení vah. Worker a finalizátor porovnávají popis s uloženým modulem. Worker ověřuje i parametry volání. Formáty uložených vah zůstaly ve verzi 1.

[Nezávislý provider a trainer](../code/tests/unit/training/test_foreign_quantizer.py) prošly plánováním, zmrazením zdrojů, PTQ, publikací, QAT z ověřeného checkpointu a načtením do nové instance modelu. Používají vlastní algoritmus s existujícím symetrickým formátem. Nový formát by vyžadoval vlastní popis a podporu v SDK. OpenVLA při plánování QAT ověřuje skutečný GPTQ export. Při finalizaci kontroluje neměnné tenzory, kalibraci, cílové vrstvy a při výběru kroku 0 i shodu vah a otisků výstupů.

Celkem prošlo 561 různých testů OVLABu a 57 testů obou pluginů a knihovny podpory. Samostatná oprava testu Compose `c43da9b` připojila testovací plugin k aktuálnímu rozhraní. Test lokálního HTTP serveru běžel samostatně na loopbacku. Kontrola [plánu H3‑Q](measurements/implementation-sources-20261212.json) (`ovlab-plugin-openvla-quic@9a4f3af/h3-q-workflow.yaml`) ověřila pět trénovacích a čtyři evaluační uzly, včetně čtyř výběrů kvantizačního modulu.

### Bitová shoda proti OVLABu `4ef9fb5`

[Opakovatelný test](../code/tests/manual/README.md#quantization-parity-across-revisions) na malých modelech se seedem 7 zahrnuje symetrické RTN, GPTQ a QAT pro 2, 3, 4, 6 a 8 bitů se skupinami po řádku, 32 a 64, dále afinní INT4 g128 RTN, GPTQ, AWQ a obě QAT. Každá dvojice revizí používala stejné zařízení.

| Měření | Shoda před a po úpravách | SHA‑256 souhrnu |
| --- | --- | --- |
| RTX 4090 | 50 případů, 188/188 otisků | `61e50a8d4f1d01a2898b7f01ce3a3853f9d6a68d638274863bed691151d6fb79` |
| CPU | 50 případů, 188/188 otisků | `d37bd91003cd63699d328a0c109878f3e18fb5e1885138b6ed33c930bffaac7c` |
| OpenVLA proti `c1c48b8`, dvě malé lineární vrstvy na CPU | 15/15 dvojic manifestu a souboru vah pro RTN, GPTQ a QAT v kroku 0 | `31f18625df0b6138a517611f805d5ef161190cb2cf388dffe4cd0b31735bb168` |

Finalizátor bez PyTorch zkontroloval čtyři archivní exporty ze dne 10. 12. Každý obsahuje 436 vrstev. GPTQ i jeho QAT mají 1 308 tenzorů o celkové velikosti 3 808 389 184 bajtů bez hlavičky. AWQ i jeho QAT mají 1 739 tenzorů o velikosti 3 814 530 048 bajtů. Na RTX 4090 se po načtení archivních `q4g` a `q4a` přes registrovanou policy OpenVLA‑7B shodovalo vždy 224/224 hodnot akcí (4 × 8 × 7) s uloženou referencí. Tyto dva archivy ještě používají `legacy-norm-only`.

Podklady jsou lokálně v `runs/quantization-contracts-local/`. Kvalifikace v této fázi nezahrnovala novou kalibraci celého 7B, celý průchod v kontejnerech, A100, více GPU ani nové rollouty. Produkční registr zůstává připnutý na předchozí revize.

## Modularizace tréninku a obnovy z 14. 12. 2026

OVLAB `c72933f`, `8055960` a `22998c0`, OpenVLA support `d6fb42a`, OpenVLA `c1c48b8` a QuIC `12b10c5` řeší první oblast z tabulky modularity níže. Prošlo 340 různých cílených testů, z toho 291 v OVLABu včetně samostatně spuštěného testu lokálního HTTP serveru a 49 v knihovně podpory a obou pluginech. [Návod pro pluginy](../code/packages/ovlab-policy-sdk/README.md#optional-indexed-pytorch-recovery) popisuje připojení dalšího modelu.

| Rozhraní | Odpovědnost a ověření |
| --- | --- |
| `TorchIndexedRecovery` | SDK obnovuje kurzor, pojmenované parametry, buffery, optimizer a globální RNG Pythonu, NumPy a PyTorch včetně CUDA. Kontroluje pořadí parametrů v každé skupině i nastavení numeriky. Výběr tenzorů, kolátor, ztráta a stav specifický pro model patří pluginu. Import při plánování nepoužívá Torch ani NumPy. |
| `validate_checkpoint_schedule` | PEFT a obě QAT akceptují interval v krocích, minutách nebo obojí. Ukládají na dokončeném kroku optimizeru. PTQ má pouze finální export. |
| `BestValidationWeights` | Obě QAT vybírají první minimum včetně kroku 0. Po obnově ověří průběh validace vůči potvrzeným metrikám a u nových stavů i SHA‑256 nejlepších vah. Na malém modelu s maskovanými akcemi prošly u GPTQ i AWQ oba scénáře, výběr změněných kódů i návrat ke kroku 0, se stejnou velikostí tenzorů a shodou mezi fake kvantizací a dekódováním. |
| Report | `system_metrics.statistics.gradient_clipping` uvádí počet zaznamenaných kroků, počet ořezů, jejich podíl a statistiky norem po skupinách. Chybějící údaje nezapočítává. Při kontrole archivních QAT z 10. 12. vyšel ořez u GPTQ ve 2 ze 3 kroků a u AWQ v 0 ze 3. U obou byla nejlepší počáteční validace. |

### Kontrola numeriky na RTX 4090

Na OpenVLA‑7B s A3, LIBERO‑10 a režimem `sdpa-math` se při seedu 7 shodují všechny tři kroky z předchozího měření níže. Ověřen byl přechod ze stavu uloženého původním kódem (`2f8660f` a support `71ebef6`) po kroku 1 do nového SDK, nový nepřerušený běh i přerušení a obnova v novém SDK. SHA‑256 záznamu vstupů, gradientů a aktualizací i všech tří výstupů jsou stejné jako 13. 12. Menší test na CPU a CUDA navíc ověřil čtení v obou směrech přes hranici epochy. Staré stavy nemají jmenné pořadí optimizeru ani úplná nastavení numeriky. Ověření souborového formátu zachovává požadavek CLI na shodný plán, obraz a runtime.

Původní volba `eager` nezaručovala při načtení OpenVLA v Transformers 4.40.1 použití této implementace. Záznam skutečného backendu odhalil SDPA s povolenými optimalizovanými kernely. Při přímém srovnání původní a nové smyčky se vstupy i počáteční váhy shodovaly. Rozdíl nastal už v gradientech čtyř projekcí před prvním ořezem. Porovnání obou funkcí ořezu nad kopiemi stejných gradientů dalo totožné bajty u všech osmi tenzorů ve všech třech krocích. Historické běhy bez záznamu skutečného backendu nelze považovat za referenci pro `eager`.

Po opravě se explicitní `eager` na malém modelu Llama shodoval s nativní implementací ve výstupech a gradientech. OpenVLA‑7B s touto volbou zaznamenal skutečný backend `eager` a nulovou odchylku po načtení exportu. Tento test nekvalifikuje determinismus `eager` mezi procesy.

V [ukázkovém receptu H3‑Q](measurements/implementation-sources-20261212.json) (`ovlab-plugin-openvla-quic@9a4f3af/h3-q-workflow.yaml`) teď fáze PEFT výslovně používá `sdpa-math` a `torch-dataloader/v1`. Obecné výchozí nastavení pluginu se nezměnilo. Plán obsahuje pět trénovacích a čtyři evaluační fáze. Dvě samostatná spuštění PEFT se seedem 42, konstantním LR 0,0001 a vzorky `[16, 15, 2]` skončila shodným validačním L1 `0.5557606220245361`. Shodné SHA‑256 jsou v tabulce.

| Soubor | SHA‑256 obou běhů receptu |
| --- | --- |
| `adapter.safetensors` | `471326457e26e5405ab8011ba034bebebd967323f1b45beb04123f134badf6c7` |
| `action_head.safetensors` | `484553544afdcc4a141dbb622cc9d7fd0044f5a2356716b8c3cc22c9cae1d17c` |
| `reload-reference.npy` | `222d3819e5180c55907acf19bda86d07507ab281fa8db0ee33f925ecdbfcb804` |
| `trace.jsonl` | `20825867a53022a8469e98effa592300ad2a35f008c82fcecdfcb5f87ed57377` |

Lokální podklady jsou v `runs/torch-recovery-local/`, souhrn výsledků v `recipe-evidence.json`. Běhy používají lokální zdroje a procesy na hostiteli. Zůstává celý kontejnerový průchod PEFT → PTQ → QAT → evaluace a kvalifikace na A100 a více GPU.

## Opravy a ověření z 13. 12. 2026

Šest nálezů z revize bylo opraveno v lokálních checkoutech. Testy používaly lokální registr a trénovací kód přímo v hostitelském prostředí. Zbývá průchod od nově vytrénovaného adaptéru k vyhodnocení změněných vah v jednom produkčním kontejnerovém workflow.

| Oblast | Změna | Ověření |
| --- | --- | --- |
| Rozpočet PEFT | Support `b91aa5d`, QuIC plugin `523e04e`. Recept má limit 2 200 000 a používá dostupný backend `eager`. Trainer porovnává inventář i skutečný počet parametrů optimizeru. Při gradient checkpointingu dědí vlákno autogradu stejný QuIC kernel jako forward. | Test přesně na hranici a o jeden níže. OpenVLA‑7B na RTX 4090 dokončil tři kroky se 2 141 272 parametry. Změnily se všechny čtyři tenzory adaptéru i čtyři tenzory hlavy. Odchylka při inicializaci a po reloadu byla nulová. Špička alokace PyTorch byla 14,33 GiB. |
| Kalibrace | QuIC plugin `053d60a`. Finalizátor kontroluje partition, SHA indexu SQLite, seed, pořadí a konkrétní dvojice epizoda a krok včetně stride a limitů. | Negativní testy pokrývají oba případy 999999, duplicity, záměnu pořadí i neplatné kroky ve shodně deklarovaném indexu. Ověření dvou skutečných indexů LIBERO proběhlo bez Torch a TensorFlow. |
| Pevné QAT | SDK `308066b`, QuIC plugin `9825c2e`. Plán obsahuje otisk hlavičky a všech bajtů mimo měnitelné kódy. Finalizátor ověří i rodičovský manifest a validační krok. | Testy pro GPTQ i AWQ odmítly změny měřítek, nulových bodů, škál AWQ, necílových kódů a původu. Oba archivní exporty o 436 vrstvách prošly kontrolou shody v kroku 0. |
| Sloučené váhy | SDK a standardní modul `7e17ca0`, QuIC plugin `1bc3785`. Nové PTQ vyžaduje `ovlab.merged-linear/v1` s SHA váhy a výstupu na prvním bázovém vektoru včetně biasu. Staré overlaye hlásí `legacy-norm-only`. | Na RTX 4090 prošla kalibrace RTN a opětovné načtení všech 436 vrstev s novým adaptérem A3. Malé GPU modely GPTQ a AWQ odmítly změnu znamének při stejné normě a po obnovení původních vah přesně reprodukovaly výstup. |
| Pořadí a determinismus | SDK `079ae01`, support `500d063` a `71ebef6`. Volby `training.sampler: torch-dataloader/v1` a `training.attention_backend: sdpa-math` jsou explicitní. Indexované pořadí lze použít i při ukládání jen na konci. | Testy porovnaly čtyři epochy a všechny pozice obnovy s PyTorch DataLoaderem. Na GPU proběhl samostatný test obnovy níže. |
| Uzamčení workflow | OVLAB `6ed1644` a `e72e456`. Uzel zachová výběr modulu včetně zdrojů, normalizovaného nastavení a protokolu. Launcher kontroluje společný otisk a ověření běhu porovnává uložené plány. | V oddělených procesech prošly oba PTQ a oba QAT uzly s nezměněným modulem. Změna jediného souboru v testovací kopii modulu vedla k odmítnutí všech čtyř výběrů. |

Po opravách prošlo 362 různých cílených testů. OVLAB pokryl 321 případů včetně dvou testů s lokálním socketem a kontroly chybějícího nebo pozměněného výběru kvantizátoru. Dalších 41 testů pokrylo knihovnu podpory a oba modelové pluginy.

Při opětovném načtení archivních variant `q4g` a `q4a` přes plugin na RTX 4090 se u každé shodovalo všech 224 hodnot akcí bit po bitu se zaznamenanou referencí (4 vstupy × 8 kroků × 7 souřadnic). Obě varianty načetly všech 436 vrstev v režimu `legacy-norm-only`. Zkouška ověřuje zpětnou kompatibilitu. Nová kalibrace všech vrstev GPTQ a AWQ s otisky `ovlab.merged-linear/v1` zůstává součástí další kvalifikace.

### Obnova PEFT na RTX 4090

OpenVLA‑7B, A3 s hlavou 8 × 7, LIBERO‑10, PyTorch 2.2.0+cu121, seed 7, batch 1, matematická SDPA a striktní determinismus. Nepřerušené tři kroky a běh s obnovou po prvním kroku měly shodné vzorky `[1, 9, 15]`, LR `[0.0001, 0.000055, 0.00001]`, ztráty, normy a validační L1 `0.6269741058349609`. Pořadí odpovídalo PyTorch DataLoaderu nad stejným indexem. Identita historických vstupů Leonarda se musí ověřit zvlášť. Lišily se časové a paměťové údaje.

| Soubor | Shodný SHA‑256 po obnově |
| --- | --- |
| `adapter.safetensors` | `1cb1d75619fd797d7b90a0787e285c7d550332f100a9fe3979583e3058d437dd` |
| `action_head.safetensors` | `893e118d28e3674504a91951f38d44457c740b575e91a4f3aee9dcc08e3db8e4` |
| `reload-reference.npy` | `e9aec898ff4291db48157002544533d9d75123ab655a809bd958bbdf6a955c76` |

Ve druhém páru běhů se v každém kroku shodovaly otisky pěti vstupních tenzorů, gradientů před ořezem i po něm a všech osmi trénovaných tenzorů před aktualizací i po ní. Každý krok změnil všech osm tenzorů. Soubory `trace-full/trace.jsonl` a `trace-restart/trace.jsonl` mají shodný SHA‑256 `b053023b40c5293303003b856b5a6612aaadfaa94abcfa0e6bc41410fcf89861`. Výše uvedené tři výstupy se shodovaly ve všech čtyřech bězích.

Lokální evidence je v `runs/critical-review-local/`. Složky `peft2`, `uninterrupted` a `restart` obsahují výsledky jednotlivých testů. `identity-result.json` obsahuje nové otisky po sloučení, `provider-reload.json` porovnání archivních akcí a `locked-plan.json` výběry všech kvantizátorů. Výchozí registr a vzdálené piny zůstaly beze změny.

## Původní nálezy z 12. 12. 2026

| Priorita | Nález a dopad | Kde opravit a jak ověřit |
| --- | --- | --- |
| P0 | [Smoke recept](measurements/implementation-sources-20261212.json) (`ovlab-plugin-openvla-quic@9a4f3af/h3-q-workflow.yaml`) projde plánováním devíti fází. PEFT zdědí limit 1 000 000 parametrů. Čtyři projekce A3 mají 14 880 parametrů a hlava 8 × 7 má 2 126 392. [Trainer](measurements/implementation-sources-20261212.json) (`ovlab-openvla-support@0e38c20/training_quic.py`) odmítne 2 141 272 před načtením vah. | V receptu výslovně nastavit rozpočet, například 2 200 000. Stejnou funkci pro výpočet počtu použít při kontrole inventáře i ve workeru. Otestovat limit přesně na hranici a o jeden níže. Oprava původního odhadu VRAM. [Plánovač](measurements/implementation-sources-20261212.json) (`ovlab-openvla-support@0e38c20/training_profiles.py`) pro BF16 QuIC používá 23 GiB i po zvýšení limitu. Přechod na 27 GiB se vztahuje k LoRA. |
| P0 | [Finalizace PTQ](measurements/implementation-sources-20261212.json) (`ovlab-plugin-openvla-quic@9a4f3af/derived_training.py`) kontroluje počet vzorků, příslušnost epizody a nezápornost kroku. Samostatně prošly index 999999 i krok 999999 u epizody o dvou snímcích. Chybný původ se pak přenese do vylučování epizod QAT. | Datový plugin musí doložit uspořádanou vazbu index → epizoda → krok včetně stride, limitu a otisku vstupu. Ověřit shodu partition s profilem, výběr podle seedu nebo explicitního manifestu, rozsah, duplicity a pořadí. Prohodit dvě platná ID v negativním testu. |
| P0 | [Finalizace QAT](measurements/implementation-sources-20261212.json) (`ovlab-plugin-openvla-quic@9a4f3af/derived_training.py`) přijala i dvojnásobná měřítka při režimu s pevnými měřítky. Platný SHA souboru potvrzuje uložené bajty, správnost změny vůči rodiči vyžaduje samostatnou kontrolu. | V plánování odvodit z ověřeného PTQ otisky neměnných částí. Při finalizaci povolit změny jen v kódech cílových vrstev. Porovnat scales, zeros, AWQ kanály, necílové váhy, původní kalibraci a seznam cílů. Pro krok 0 vyžadovat totožný payload. Otestovat porušení jednotlivých podmínek u GPTQ i AWQ. |
| P1 | [Dekodér INT4](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/affine_int4.py#L104) používá pro sloučenou vrstvu tvar a normu. Záměna řádkového vektoru `[1, 0]` za `[0, 1]` projde. QuIC navíc ověřuje soubory báze, adaptéru i hlavy. Samotná norma nezachytí rozdíl po sloučení. | Zavést verzovaný otisk kanonických bajtů po sloučení včetně dtype a tvaru a samostatný otisk výstupu na pevném vstupu. Starší manifesty číst s výslovně omezenou úrovní ověření. |
| P1 | Obnova indexovaného tréninku reprodukuje vlastní pořadí OVLABu. Původní trainer používá generátor PyTorch. Pro 32 vzorků, seed 7 a batch 8 začal [sampler SDK](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/training_data.py#L132) dávkou `12 15 23 13 20 31 26 18`, původní způsob dávkou `25 6 15 30 31 19 3 18`. U PEFT volba `attention_backend` povoluje explicitně pouze `eager`. | Přidat volitelný replay pořadí podle stabilních ID a verzi algoritmu do identity plánu. Oddělit míchání od četnosti ukládání. Uložit požadovaný i skutečný backend včetně matematické SDPA. Porovnat pořadí přes hranici epochy a po obnově, vstupní tenzory, gradienty a aktualizace. |

V revizi prošlo 334 cílených lokálních testů. Z toho bylo 309 testů tréninku, workflow, backendů, rolloutů a metrik v OVLABu a 25 testů supportu a obou modelových pluginů. Dva testy vyžadovaly povolený lokální socket. Inventář pro výpočet rozpočtu vznikl na zařízení `meta` z lokálního OpenVLA‑7B `47a0ec7` bez alokace vah.

Negativní zkoušky nad rámec sady použily dočasné kopie [testu řetězce](measurements/implementation-sources-20261212.json) (`ovlab-plugin-openvla-quic@9a4f3af/test_derived_training.py`) na CPU s GPTQ. Pokaždé se před exportem změnila jediná hodnota, následovaly běžné kroky finalizace, ověření a navázání evaluace. Změnu již zapečetěného souboru existující test správně odhalí. Zkouška normy se týkala samostatného dekodéru. Opravy z 13. 12. zahrnují trvalé regresní testy těchto případů.

## Stav při revizi a doporučení k modularitě

| Oblast | Hranice při revizi | Další krok |
| --- | --- | --- |
| Trénink a obnova | SDK už poskytuje kurzor, LR, normy, ořez a atomické recovery. [IndexedRecovery](measurements/implementation-sources-20261212.json) (`ovlab-openvla-support@0e38c20/training_recovery.py`) stále vlastní opakovaně použitelné ukládání PyTorch parametrů, optimizeru a RNG. | Nabídnout volitelný PyTorch adaptér bez importu Torch při plánování. V pluginu zachovat výběr parametrů, kolátor, ztrátu a specifický stav. Sjednotit validaci periodických voleb včetně času a evidenci nejlepšího kroku. Doplnit v reportu podíl kroků s ořezem po skupinách i pro výchozí režim. |
| Kvantizace | Registr umí sedm providerů. [SDK](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/quantization_module.py) popisuje metodu, režim, formát a kalibraci. Výsledný objekt má různá implicitní API pro symetrické a asymetrické PTQ i QAT. Plugin znovu vypočítává geometrii INT4 a rozhoduje o AWQ tenzorech. | Verzovat zvlášť protokoly pro kvantizaci vah, kalibraci modelu a QAT. Deklarovat typy vrstev, dtype, geometrii, nulové body a režim načtení. Sdílet popis formátu mezi kodérem, finalizátorem bez Torch a loaderem. Modelu ponechat topologii, výjimky pro hlavy, merge a forward. Vyzkoušet cizí provider i nezávislý malý plugin přes celý řetězec až po reload. |
| Identita workflow | [Plán workflow](../code/apps/benchctl/src/ovlab_benchctl/experiment_workflow.py#L542) zkontroluje provider, výsledek výběru zahodí. [Trénovací plán](../code/apps/benchctl/src/ovlab_benchctl/training_profiles.py#L215) ho znovu vybere a uzamkne pro daný běh. | Uložit normalizované nastavení a otisk výběru i u uzlu workflow. Změna zdrojů mezi dvěma fázemi musí vést k odmítnutí nebo k použití původního balíku. |
| Data a offline srovnání | Core páruje identické plány a ID. Standardní modul počítá tokenové a spojité metriky. Čtení RLDS, rozdělení epizod a kontrola překryvů jsou v supportu a pluginech. | Sdílet pravidla výběru a průniku epizod. Zkontrolovat holdout i vůči PEFT a datům pro fit normalizace při změně partition. Doplnit QuIC export chunků s maskou platných kroků do společného srovnání, oddělit validační výběr a test, reportovat pokrytí, velikost payloadu i souboru, bity na váhu, VRAM a latenci. |
| Rollouty a statistika | Obnovitelné jednotky patří runneru, otisk resetu benchmarku, párové ΔSR, bootstrap a McNemar metrickému modulu. `eval compare` kontroluje mřížku, seedy a počáteční stavy. | Doplnit plán velikosti vzorku podle nesouhlasných párů a odhad GPU hodin podle politiky, sady a horizontu. Ověřit přerušení a agregaci téhož plánu na jednom a více workerech. |
| Orchestrace | `--resume-run` obnovuje samostatný trénink. Workflow spouští `train run` a omezuje počet paralelních fází přes `max_workers`. QuIC PTQ/QAT vyžadují jeden rank. | Navázat na [Studio O3, O5b a O7](WORKFLOW_STUDIO_PLAN.md). Potřebujeme obnovu grafu, výhradní přidělení GPU a distribuci rollout jednotek. Slurm adaptér má zajistit přenos signálů, předem podaného nástupce, STOP, limit segmentů a bezpečnou obnovu na jiné alokaci. DDP jednoho modelu vyžaduje vlastní deklaraci a test pádu ranku. |

## Pořadí kvalifikace

1. **Lokálně na CPU** jsou P0 a negativní testy uzavřené. [Samostatný registrovaný trainer](../code/tests/unit/training/test_training_plugins.py#L187) v `e1e3367` použil oba standardní asymetrické providery GPTQ a AWQ bez závislosti na OpenVLA nebo LIBERO. V obou případech proběhla kalibrace vrstvy 137 → 8, zápis safetensors, finalizace, ověření publikovaného checkpointu a načtení přes SDK do nové instance. Výstup se změnil vůči původnímu modelu a po načtení se přesně shodoval s výstupem po kvantizaci. Nezávislý kvantizační modul a navazující QAT pokryla fáze 3 výše.
2. **Lokálně na GPU** projít všechny fáze opraveného smoke receptu v čistých obrazech. Samostatně porovnat obnovený i nepřerušený QAT pro obě inicializace. Zahrnout případ s vybraným krokem nad nulou a prokazatelně změněnými kódy, přesný fake forward proti reloadu a stejný rozpočet bajtů. Při zhoršení ponechat krok 0. Dosavadní pilot s LR 0,01 vybral krok 0 v obou větvích. Čtyři krátké rollouty ověřily přenos stejných vah.
3. **Referenční experiment** oddělit od A3 smoke. H3‑Q z Cineca používá B1‑ALLM, seed 7, 10 000 kroků, warmup 500, kosinus 3e‑4 → 3e‑5 a společný ořez 1,0. Připravit samostatný profil a odpovídající LoRA r32/α16 kontrolu. Rozlišit nesloučenou BF16, sloučenou q0, q4r, q4g, q4a a obě QAT. Symetrické INT2/3/4/6/8 a runtime režimy BitsAndBytes evidovat zvlášť. Asymetrická větev zde podporuje INT4 g128. Distilace a smíšená přesnost zůstávají dalšími experimenty.
4. **Nasazení a A100** ověřit z čistého checkoutu se vzájemně dostupnými piny, bez lokálních manifestů a připojených náhrad kódu. Připnout SIF, revizi pravidla pro nulové kanály, adaptér, normalizaci, skutečné uspořádané kalibrační vstupy a očekávané tenzory. Oddělit původní smoke `66810147` od pozdější revize. Doložit jednotlivé mezivýsledky i akce. Historický [DDP smoke](HPC_EXECUTION.md#leonardo-two-gpu-training-smoke--2026-12-08) ověřil malý trainer.
5. **Více GPU a LIBERO** doložit různá UUID, umístění EGL, obnovu po pádu a úplnost párů. U DDP navíc globální dávku, kurzory a RNG všech ranků a jedinou publikaci. Teprve na rozlišených politikách vyhodnotit plný horizont a předem stanovený počet párů. Původní QuIC‑WC a ASVD ponechat v samostatném projektu.

Při vydání synchronizovat registr, návody `TRAINING.md`, `docs/QUIC_MIGRATION.md` a `docs/MODULES.md`. Přenést malé referenční manifesty, skripty a kontrolní součty z lokálních `runs/` do reprodukovatelné kvalifikační sady. Velké váhy a data ponechat v úložišti artefaktů.
