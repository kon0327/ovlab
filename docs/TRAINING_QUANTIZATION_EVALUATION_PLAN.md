# Plán rozšíření OVLABu pro trénink, kvantizaci a evaluaci

Aktuální [revize implementace doplněná 15. 12. 2026](TRAINING_IMPLEMENTATION_REVIEW.md) rozlišuje ověřené části a blokátory další kvalifikace. Starší výsledky níže se vztahují vždy k uvedenému scénáři.

Fáze 4 sjednotila pravidla pro epizody a oddělila výběr checkpointu od testu. [Lokální ověření na RTX 4090](TRAINING_IMPLEMENTATION_REVIEW.md#lokální-ověření-na-rtx-4090) zahrnuje maskované akční chunky QuIC PEFT a RTN INT4. [Fáze 5](TRAINING_IMPLEMENTATION_REVIEW.md#párový-pilot-na-rtx-4090) doplnila plán velikosti vzorku a odhad GPU hodin. Obnovu po přerušení jsme ověřili na dvou souběžných procesech na CPU, čtyři páry LIBERO na jedné RTX 4090. Kvalifikace více fyzických GPU zůstává otevřená.

Fáze 6 doplnila obnovení grafu, rezervace GPU, TCP workery a omezené řetězy Slurmu. [Ověření na RTX 4090](TRAINING_IMPLEMENTATION_REVIEW.md#ověření-orchestrace-na-rtx-4090) zahrnulo přerušení a obnovení QuIC‑PEFT na LIBERO‑10 a porovnání 416 souborů NPY s fází 5. Skutečné plánování na clusteru a multi-GPU kvalifikace zůstávají otevřené.

Navazující implementační etapy pro společné kvantizační moduly, reprodukci Leonarda a QAT jsou v [plánu kvantizačních modulů](QUANTIZATION_MODULES_PLAN.md).

Schválený směr z 7. 12. 2026. OpenVLA, QuIC a LIBERO slouží jako první integrace a kvalifikační scénáře. Společná rozhraní ověříme i s nezávislým testovacím pluginem. QuIC‑WC zůstává v `quic-wc-mpv`.

## Hranice mezi komponentami

| Vrstva | Odpovědnost |
| --- | --- |
| OVLAB SDK a orchestrace | Identita vědeckého plánu, manifesty připravených dat a artefaktů, životní cyklus běhu, předávání ověřených výstupů, evidence a validace schopností pluginu. |
| Sdílený kód pro trénink | Deterministické plánování výběru vzorků, výpočet LR z kroku optimizeru a společná pravidla reportování. Výpočty nad tenzory, ořez gradientů, RTN/GPTQ a fake kvantizace patří do sdíleného kódu pro PyTorch v runtime. |
| Datový, modelový a benchmarkový plugin | Čtení datového formátu, předzpracování, optimalizované parametry, definice vrstev, objective, stav traineru a runtime, ověření modelových vazeb, identita úlohy a počátečního stavu. |
| Runner a execution backend | Runner plánuje a obnovuje jednotky evaluace. Backend přiděluje dostupné GPU, spouští kontejnery a zaznamenává alokaci a skutečnou konfiguraci. |
| Metrické a reportovací moduly | Metriky z výstupů modelů či kanonických epizod počítá metrický modul. Reportovací modul zobrazuje jejich hodnoty a pokrytí. |

Core, plánování a validace na hostu fungují bez importu PyTorch. Stávající profily a pluginy si ponechají své výchozí chování. Nové schopnosti jsou explicitní a ověřují se před startem. Existující kanonické běhy a připnuté obrazy zachovávají svoji identitu.

## Fáze a akceptace

### 1. Společné základy

- **Data a determinismus.** Využít existující manifesty a stabilní ID. Pro připravená indexovatelná data zavést obnovitelný seedovaný výběr. Stav odvodit od skutečně spotřebovaných dávek až po dokončeném kroku optimizeru. Rozlišit požadovaný režim determinismu a skutečně použitý runtime. Kvalifikovat bitovou shodu v rámci připnutého prostředí. Na OpenVLA zvlášť ověřit matematický SDPA a shodu předzpracování tréninku a policy.
- **LR a metriky tréninku.** Sdílený plán `constant`/`cosine`, warmup a minimální poměr. Násobitel se počítá z čísla optimizer kroku a násobí základní LR každé skupiny. Plugin pojmenovává a sestavuje skupiny. Sdílený runtime měří normy před ořezem a umí společný či skupinový ořez. Report uvádí LR, normy a podíl kroků s ořezem. Konstantní LR a společný ořez zůstanou výchozí. Pevná periodická validace, výběr nejlepšího kroku a ukončení při NaN nebo nekonečné hodnotě využijí stav resume.
- **Offline srovnání.** Spárovat stejná ID a stejný holdout. Plugin dodává výstupy přes obecný kontrakt. Metrický modul používá deklarované typy výstupů. Pro tokenové politiky ověřit teacher-forced `KL(ref ‖ varianta)`, top‑1, greedy shodu a volitelně `relL2`. Pro spojitou politiku porovnávat akce. Rozhraní má fungovat bez závislosti na rollout replay a bez úprav policy RPC potřebných jen kvůli interním logits.
- **Identita artefaktů.** Navázat na existující obsahově adresované checkpointy a manifesty. Evidovat vstupní artefakt, revizi, verzi formátu, datový manifest a kód. Modelové metody při načtení ověří cílové původní váhy a doloží otisky výstupu změněných vrstev na pevném vstupu.
- **Akceptace.** Nezávislý testovací plugin projde pořadím dat před obnovou a po ní, výpočtem LR po navázání, srovnáním na stejných vzorcích a detekcí nesouladu artefaktů. OpenVLA ověří totožné dávky v reálném LIBERO datasetu a regresi profilu bez nových voleb.

### 2. Resume a referenční LoRA

- Trainer poskytne stav tréninku včetně optimizeru, RNG, pozice v datech, normalizace, stavu periodické validace a počátečních hodnot potřebných pro kontroly. OVLAB zajistí atomický zápis, SHA‑256, retenci, zámek a ověření kontraktu běhu. Po obnově se kroky za posledním potvrzeným stavem přepočítají. Finalizace je opakovatelná a pouze ověřený finální výstup splní závislost evaluace.
- Nejdřív kvalifikovat ruční navázání a workflow v jedné alokaci. Potom Slurm signály a řetězení s předem podaným nástupcem, stavem pokračování, `STOP`, limitem segmentů a evidencí jobů. Ověřit `SIGUSR1`, `SIGTERM`, pád mezi checkpointy a pád během finalizace. Tréninkové běhy lze pak rozdělovat po jednotlivých GPU stejným backendem jako evaluační workery.
- `ovlab-openvla-support` a `ovlab-plugin-openvla-quic` doplní LoRA s `mlp_chunk` a kontrolu jen s hlavou ve stejné smyčce jako QuIC. Referenční recept je `r=32`, `α=16`, aktivní `Linear` mimo `lm_head`. Služba načítá `lora-adapter/v1` nesloučený a ověřuje identitu. Sloučení je explicitní export s naměřenou odchylkou. Ověřit identitu při inicializaci, stejné dávky, reload, stav obou skupin a akce vrácené službou.

### 3. RTN/GPTQ a společný kvantizační artefakt

- Definovat obecný kontrakt přípravy ověřeného odvozeného checkpointu a využít workflow finalizaci a `checkpoint_from`. Plugin deklaruje metodu, podporované cíle a loader. OpenVLA poskytne první PTQ implementaci s existující policy cestou. Stávající varianty BitsAndBytes dále používají svou dosavadní cestu.
- RTN a GPTQ používají shodný zabalený formát s BF16 měřítky. Kalibrovat deterministicky na trénovacím splitu, validovat na oddělených epizodách, akumulovat `XᵀX` v FP64 a evidovat metodu, vrstvu, bity, skupinu a váhovou identitu. Samostatně měřit skutečnou velikost souboru, bity na váhu, poměr vůči BF16, VRAM a latenci. První loader rozbalí cíle do BF16 při načtení.
- Ověřit GPTQ proti RTN pro `H = I` i na korelovaných datech, bitový round-trip zabaleného artefaktu a selhání při záměně zdroje. První pilot OpenVLA provede BF16, RTN INT4 a GPTQ INT4 g128 na 46 vrstvách DINOv2 MLP.

### 4. Obnovitelné rollouty, páry a více GPU

- Materializovat pevný plán `úloha × blok pokusů` se stabilními globálními indexy. Potvrdit kompletní výsledky jednotek atomicky. Při obnově přeskočit ověřenou práci a opakovat nedokončené jednotky. Agregovat v pořadí plánu až po ověření identity, úplnosti a unikátních párů. Identita benchmarkového plánu, seed a identita počátečního stavu jsou součástí ověření.
- Přidat párové ΔSR, počty nesouhlasných párů, přesný McNemarův test a bootstrap stratifikovaný po úlohách. Wilsonův interval zůstává pro úspěšnost jednotlivých politik. Po pilotu použít nesouhlasné páry pro plánování vzorku a ověřené historie pro odhad GPU hodin podle checkpointu, sady a režimu akční hlavy.
- Nejprve jedna policy a benchmark worker na GPU, potom 2–4 GPU v jedné alokaci, poté více alokací. GPU a síť spravuje execution backend přes stávající neutrální požadavky. Shodné jednotky a seedy ověřit s jedním a více workery a po výpadku. Na Leonardu doložit rozdílná GPU UUID, správné EGL umístění a úplnost po obnově. Sdílení více služeb na GPU lze kvalifikovat s měřením VRAM a propustnosti po tomto kroku.

### 5. QAT a distribuovaný trénink

- Zahájit QAT hustých vah v INT3 z GPTQ, s FP master vahami, fake kvantizací a STE. Začít s CE, poté doplnit znovupoužitelný cíl distilace s předpočítanými logity. Export používá stejnou numeriku a formát jako PTQ. Ověřit shodu forwardu s načteným exportem, resume a nejlepší krok. Kandidáta porovnat s GPTQ při stejném rozpočtu bajtů a až potom spustit párový rollout. INT2, LSQ, kvantizaci LLM, smíšenou přesnost a zabalené GPU kernely zařazovat podle pilotu.
- Jeden trénink na více GPU kvalifikovat jako explicitní schopnost pluginu. Nejprve DDP na jednom uzlu. Ověřit rozdělení dat, stav RNG a pozici všech ranků, globální batch, vypořádání při pádu ranku a publikaci jediného checkpointu. Sharding modelu a víceuzlový distribuovaný trénink mají vlastní kvalifikační krok.

## Pořadí práce

Základy sampleru a LR, plánování jednotek rolloutů a párová statistika mohou vznikat souběžně. Resume se napojí na ověřený stav sampleru. OpenVLA PTQ použije společnou identitu a offline srovnání. QAT použije PTQ formát, resume a výběr checkpointu. Dlouhé GPU běhy následují po lokálním ověření kontraktů a malém smoke běhu.

Referenční podklady jsou `EuroHPC/Cineca/ovlab-handoff/` a `quic-wc-mpv/instructions/ovlab-gptq-qat.md` v sousedních repozitářích. Aktualizované výsledky jsou v `EuroHPC/Cineca/docs/QUIC_B_PLAN.md` a `quic-wc-mpv/audit/2026-12-03-gptq-ptq-suites.md`. Stav HPC integrace je v [HPC_EXECUTION.md](HPC_EXECUTION.md).

## První implementační průchod

- Sdílené SDK obsahuje obnovitelný sampler, LR plán, měření a ořez gradientů a periodické recovery pro pluginy s `ResumableTrainerAdapter`. Existující run lze znovu spustit příkazem `ovlab train run PROFILE --resume-run RUN_ID` se stejným plánem a obrazem. Recovery odděluje průběžný stav od finálního artefaktu.
- Core obsahuje kontrakt pro identitu a přesné párování offline vzorků. Výpočet offline metrik z reálných forwardů a publikace výsledku mají navazující integraci v pluginech a modulech.
- Sdílené kvantizační funkce zahrnují RTN, GPTQ, BF16 rekonstrukci, účetnictví payloadu a bitové balení INT2/3/4/6/8. Kalibrační workflow a publikace použitelného PTQ checkpointu jsou další část fáze 3.
- Runner ukládá ověřené jednotky a atomicky sestavuje kanonický běh. Standardní metrický modul má Python API pro párovou statistiku s úplnou mřížkou z plánu. CLI a reporty pro automatické párové srovnání vyžadují napojení na kanonická data a benchmarkovou identitu počátečního stavu. Slurm řetězení a multi‑GPU přidělování následují na této vrstvě.

Druhá kontrola ověřila externí testovací trainer a izolované rollout jednotky. CPU smoke pokrývá obě signálové cesty resume, bitově stejné dávky a LR po obnově, opakovanou finalizaci, obnovu přerušené agregace a verifikaci kanonického běhu. Výsledky navazující kvalifikace OpenVLA/LIBERO na jedné GPU uvádí druhý průchod.

## Druhý implementační průchod — napojení pluginů

Pracujeme v samostatných vývojových checkoutech původních repozitářů pod `external/`. Lokální registr vybere tyto checkouty. Výchozí registr a ověřené cache zůstávají připnuté pro stávající běhy.

V tomto workspace se vývojové verze vybírají proměnnou `OVLAB_EXTENSION_REGISTRY=configs/extensions/training-plugins.local.json`. OpenVLA a OpenVLA‑QuIC mají v tom registru vývojové manifesty `extension.local.json` se sdíleným lokálním checkoutem `ovlab-openvla-support`. Manifesty `extension.json` v samostatných repozitářích zachovávají produkční Git piny. Při vydání se nové revize supportu a pluginů připnou společně.

1. **OpenVLA‑QuIC a OpenVLA support.** Zapojit sdílený LR plán, normy a ořez. Přidat LoRA a kontrolu jen s hlavou ve stejné trénovací smyčce jako QuIC. Uvést metodu v profilu, plánování, finalizaci a vazbě checkpointu. Runtime načte nesloučenou LoRA s kontrolou identity hostu, normalizace a akční hlavy. Sampler a periodické recovery navazují na ověřenou podporu indexovatelných dat.
2. **OpenVLA.** Připojit RTN a GPTQ k inventáři vrstev a ke stejnému předzpracování jako policy. Kalibrace pracuje s připraveným deterministickým seznamem snímků. Loader ověří checkpoint, váhy, artefakt i geometrii před aplikací a obnoví BF16. Pro první kvalifikaci je cílem DINOv2 MLP na LIBERO‑10. Offline výstupy mají stejná ID a předzpracování jako referenční výstupy.
3. **LIBERO.** Do běžného resetu epizody přidat ověřitelný otisk zvoleného počátečního stavu a nastavení resetu. Z identity benchmarku a ověřeného plánu sestavit kanonické páry pro standardní metrický modul. Stejnou cestu ověřit i přes lehký testovací benchmark. Plánování a evidence ve společném kódu používají obecný kontrakt.

Akceptace druhého průchodu zahrnuje nezávislou revizi hranic pluginů a kompatibility stávajících profilů. CPU testy pokryjí načtení artefaktu, identickou inicializaci a inference reload LoRA, RTN/GPTQ round-trip a odmítnutí záměny vah či počátečního stavu. Smoke spustí registraci, sestavení plánu a dostupné lokální runtime vstupy. Doložíme, které kontroly proběhly na testovacích modelech a které na skutečném modelu či simulátoru.

### Výsledky kontroly a kvalifikace

- Lokální registr ověřil všechny tři pluginy. Prošly jejich build plány a plán workflow, který váže výstup LoRA tréninku do evaluace přes `checkpoint_from`.
- RTX 4090 provedla tři kroky tréninku OpenVLA‑7B s LoRA `r=2` na jedné vrstvě a malou hlavou `mlp_chunk` na připravených datech LIBERO‑10. Inicializace a reload daly nulovou odchylku. Finalizovaný checkpoint `checkpoint-8037667bc57a051ce4adcb58cde64aa6` policy adaptér načetl nesloučený a vrátil akce tvaru `2 × 7`. Kontrola jen s hlavou prošla CPU cestou.
- Na RTX 4090 prošel export i načtení artefaktů RTN a GPTQ pro jednu vrstvu DINOv2 MLP v OpenVLA‑7B. GPTQ použil dva kalibrační snímky. Offline srovnání obou metod použilo dva snímky z oddělených validačních epizod LIBERO‑10. Běžný policy adaptér ověřil identitu každého artefaktu a reportoval použitou metodu.
- Skutečný LIBERO simulátor opakovaně vrátil stejnou identitu resetu pro stejný počáteční stav a odlišnou identitu pro jiný stav. `ovlab eval compare` prošel nad dvojicí zapečetěných testovacích běhů vytvořených nezávislým benchmarkem.

Na zapojení pluginů navázala kvalifikace na Leonardu a samostatné implementační průchody popsané níže.

### Leonardo a dvě GPU — 8. 12. 2026

- OVLAB na jednom uzlu Leonardo spustil připnutý Singularity obraz se dvěma A100 a ověřil DDP/NCCL s malým testovacím trainerem. Job `66714147` dokončil osm kroků reference a uložil přerušený stav po kroku 4. Job `66714149` převzal checkpoint, obnovil pozici dat a stavy obou ranků a dokončil běh s bitově stejnými váhami i metrikami. Prošel warmup, kosinový LR pro dvě skupiny, normy a ořez po skupinách.
- Na Leonardu zbývá kvalifikace DDP přímo v OpenVLA traineru, přenos varovného signálu Slurmu do produkčního workeru a běh plného kontejnerového workflow s aktualizovanými pluginy. [Evidence, kontrolní součty a postup opakování](HPC_EXECUTION.md#leonardo-two-gpu-training-smoke--2026-12-08).

### Navazující implementace

- OpenVLA reference i OpenVLA‑QuIC mají opt-in diskový index RLDS snímků a obnovují optimizer, RNG a kurzor na hranici kroku. GPU kontrola na skutečných datech potvrdila dokončení a finalizaci po restartu, shodu pořadí dávek a LR. Dva čerstvé běhy vykázaly numerický rozdíl gradientu už v kroku 1 s výchozím backendem i s `training.attention_backend: eager`. CPU kontrola ověřila bitovou shodu.
- RTN/GPTQ produkují odvozený checkpoint ve stávající fázi `train`. `checkpoint_from` váže ověřený obsah overlaye i původní checkpoint a procesor. RTN používá prázdný datový vstup. GPTQ používá trénovací epizody z vybrané RLDS partition. V kombinaci s oficiálním checkpointem LIBERO‑10 je potřeba vybrat merged LoRA policy.
- QAT INT3 inicializuje FP32 master váhy z finalizovaného GPTQ a používá jeho pevná BF16 měřítka a STE. Trénuje jen zvolené husté váhy pomocí CE na akčních tokenech. Z periodické validace vybere nejlepší stav a exportuje jej stejnou cestou jako PTQ. Lokální GPU smoke prošel od GPTQ přes dva kroky QAT po načtení artefaktu. Zahrnoval jednu vrstvu DINOv2 MLP.

### Druhá revize rozšíření

- RTN zapsalo odvozený checkpoint `checkpoint-5f48b5a454af118defa17cf7640b81d6`. Běh ověřil kanonickou vazbu `checkpoint_from` i načtení vah. Nový test současně hlídá klasifikaci dense checkpointů a merged LoRA ve skutečném registru.
- GPTQ INT3 zapsal `checkpoint-981146b6b653439110f1a995f43a4291`. QAT po `SIGUSR1` pokračovalo od druhého kroku a zapsalo `checkpoint-5d2f1f6430cb7115c56f354373e20291`. Záznamy z nepřerušené a obnovené varianty mají stejné indexy, LR, trénovací i validační ztráty a vybraný krok. Normy gradientu se lišily už v prvním čerstvém kroku. Porovnání zabalených vah našlo rozdíl o jednu kvantizační úroveň v jediném z 4 194 304 kódů. Finalizace ověřuje i trénovací partition a offline srovnání chrání před překryvem trénovacích epizod.
- Na dvou snímcích ověřené validační epizody stejné sady naměřilo teacher-forced srovnání vůči BF16 průměrné KL `0.000343425` pro GPTQ a `0.000187086` pro QAT. Zabalené tenzory obou variant mají stejný rozpočet 1 646 592 bajtů pro jednu vrstvu. Velikost vzorku slouží ke kontrole integrace.
- Cílená sada tréninku, runneru, metrik, execution backendu a vazeb checkpointů měla 405 úspěšných testů a jedno očekávané přeskočení pro starší připnutou verzi LIBERO. Samostatně prošlo osm testů backendu a 46 kontrol s vývojovým registrem pluginů. Širší sada měla 1661 úspěšných a 22 neúspěšných testů. Cílená sada ověřila tři následné opravy kontrol. Sedm dalších případů prošlo s povoleným lokálním socketem a vypnutým zápisem bytecodu do testovacích checkoutů. Zbývajících 12 selhání se opakovalo v izolované kopii výchozí revize `1112b3e`.

### Párový pilot LIBERO‑10 — 9. 12. 2026

Pilot používá oficiální merged LoRA checkpoint OpenVLA‑7B a overlaye RTN INT4, GPTQ INT3 a QAT INT3 na jedné vrstvě DINOv2 MLP. QAT pochází z obnoveného běhu. Kvůli běhovému rozpočtu jsme zvolili jeden pokus pro každou z úloh `libero/10/0` a `libero/10/1` a limit 160 kroků na pokus. Všechny varianty v daném prostředí sdílejí seedy i otisky počátečních stavů. Overlaye se při načtení rozbalují do BF16.

- Lokálně na RTX 4090 bez kontejneru vyšly dva časové limity u každé varianty. OVLAB před sestavením kanonického BF16 běhu při restartu ověřil a převzal už uložený první blok. Všechny čtyři běhy prošly kontrolou integrity a shody párového protokolu. Srovnání GPTQ–QAT má dva souhlasné neúspěchy, žádný nesouhlasný pár a ΔSR 0 procentních bodů.
- Leonardo job `66767659` dokončil čtyři varianty za 5 minut a 36 sekund. Slurm přidělil dvě A100 dvěma souběžným krokům. Každý krok provozoval policy a EGL simulátor v oddělených Singularity kontejnerech přes Unix socket. Pilot připojil ověřené zdrojové soubory a overlaye k dříve připnutým runtime obrazům. Ověřené identity vah odpovídají lokálnímu pilotu. Také tady měly všechny varianty dva časové limity a párový výpočet GPTQ–QAT má ΔSR 0 procentních bodů.
- Leonardo job `66767906` zopakoval čtyři varianty s referenčním limitem 520 kroků a deseti stabilizačními kroky. Slurm zaznamenal dvě různé fyzické alokace GPU. Běh dokončil všech osm epizod za 6 minut a 42 sekund. Ověření potvrdilo shodu seedů, počátečních stavů, checkpointu a overlayů v rámci protokolu.

| Varianta | Úspěchy při 520 krocích | Akce do úspěchu `libero/10/0` | Akce do úspěchu `libero/10/1` |
| --- | ---: | ---: | ---: |
| BF16 | 2/2 | 278 | 223 |
| RTN INT4 | 2/2 | 273 | 285 |
| GPTQ INT3 | 2/2 | 255 | 251 |
| QAT INT3 | 2/2 | 257 | 239 |

Všechny čtyři párové výpočty delšího běhu mají dva souhlasné úspěchy, nula nesouhlasných párů a ΔSR 0 procentních bodů. Výsledek pokrývá první reset dvou úloh a kvantizaci jedné vrstvy. Pro odhad vlivu na úspěšnost celé sady je potřeba více úloh, resetů a kvantizovaných vrstev.

Kanonické běhy, párové výsledky, konfigurace pilotu a evidence Slurmu jsou ve workspace v `runs/qualification-2026-12-09/`. Každé prostředí a každý protokol se vyhodnocují zvlášť. Tento příkaz reprodukuje GPTQ–QAT srovnání delšího běhu.

```bash
evidence="$PWD/runs/qualification-2026-12-09/leonardo-520"
OVLAB_RUNS_ROOT="$evidence/runs" ./ovlab eval compare \
  "$evidence/runs/$(cat "$evidence/gptq.path")" \
  "$evidence/runs/$(cat "$evidence/qat.path")" \
  --provider module:metric:metrics-standard/task-success \
  --bootstrap-replicates 1000 --json
```

## Bitová shoda s původními experimenty — 9. 12. 2026

Před rozšířením matice kvantizace má prioritu reprodukce původních experimentů. Bitová kontrola porovnává vždy stejnou metodu, stejný checkpoint a stejný vstup v původní a současné implementaci.

| Kontrola | Výsledek |
| --- | --- |
| LoRA `B0-L32M`, původní kód a OVLAB | Na RTX 4090 mají tři skutečné vrstvy modelu OpenVLA‑7B s archivními trénovanými tenzory bitově shodné výstupy i gradienty. Samostatný čtyřkrokový CPU test potvrdil také shodu inicializace, aktualizací a souboru s tenzory. |
| QuIC‑PEFT `B1-ALLM`, historický `fast_compound` a knihovní cesta OVLABu | Na stejných třech vrstvách s archivními tenzory se liší výstupy i gradienty. Největší absolutní rozdíl výstupů byl `0.0625`. Historický manifest potvrzuje `explicit-blockdiag-v1` a SHA skutečně použitého souboru `fast_compound.py`. Pět původních běhů QuIC s matematickou SDPA má shodné pořadí dat, binární hodnoty všech 600 ztrát i SHA souboru adaptéru. |
| QuIC‑WC L512 INT8 + LoRA r8 a ASVD r198 | Leonardo job `66806796` obnovil z archivních artefaktů všech 46 referenčních otisků pro každou variantu. Původní a současný kód QuIC‑WC rekonstruovaly shodné BF16 bajty vah v každé vrstvě. Kontrola použila původní Singularity obraz se shodným SHA. |
| Přepočet historických výsledků | Na 500 párech LIBERO‑10 znovu vyšlo QuIC‑PEFT `390/500` proti LoRA `335/500` a QuIC‑WC `244/500` proti ASVD `197/500`. ΔSR a počty nesouhlasných párů jsou shodné s přepočtem z původních epizod. Historický report QuIC‑B a standardní metrický modul OVLABu používají odlišný numerický výpočet McNemarovy p‑hodnoty. Zaznamenaný absolutní rozdíl je `1.93e-18`. |

Před porovnáním celých politik je potřeba zvolit historické `explicit-blockdiag-v1` v pluginu QuIC‑PEFT a připnout jeho identitu v receptu. Historický LoRA manifest vyžaduje ověřený převod doplňující otisky základních vah. Převod musí zachovat bajty adaptéru a akční hlavy a ověřit původní hash celého checkpointu. Potom lze ve stejném obrazu na A100 porovnat předzpracované vstupy, logity či chunky akcí a kroky tréninku. Přesná shoda trajektorií vyžaduje nový záznam akcí a počátečních stavů v obou runtimes. Archivní epizody uchovávají výsledky, klíče úlohy a čísla pokusů.

Skripty a surová evidence jsou ve workspace v `runs/reproducibility-2026-12-09/`. Klíčové soubory jsou `peft-trained-layers.json`, `quic-math-original/summary.json`, `wc-gpu/summary.json` a `archived-outcomes.json`.

### QuIC‑PEFT s kernelem z Leonarda

Následující měření z 9. 12. používá tehdejší vývojovou revizi. [Přehled revizí a kompatibility adaptérů z 26. 12.](H3_Q_QUALIFICATION.md#které-adaptéry-načte-nová-revize) uvádí současný stav. Při přechodu na `b931089` je důležité rozlišit adaptéry vytvořené na `9e0288c` a `8ee913f`.

Nasazený `fast_compound.py` na Leonardu má SHA‑256 `5bab9d41360db435a6ecdca33d8205b5404a117fca8d23d3c270421620ccb52b`. Stejný soubor je v Cinece a v referenčním manifestu tréninku B1‑ALLM. Implementaci `explicit-blockdiag-v1` poskytuje `quic-peft-vla` `7aa4904`. `openvla-quic` `9e0288c` ji používá pro nový trénink a při načtení obnoví režim z adaptéru. Výchozí profil OVLAB ji vybírá přes `training.peft.compound_application`. Trénovací plán a finalizovaný adaptér musí uvádět stejný režim. Sdílená podpora je v `0e38c20`, integrace a připnuté zdroje v pluginu `b95867f`.

Původní plný adaptér B1‑ALLM se stejnou akční hlavou a stejným modelem OpenVLA‑7B vrátil na RTX 4090 bitově shodné akce ve třech cestách. Porovnali jsme historický kernel, nový samostatný upstream a skutečný OVLAB provider na čtyřech snímcích LIBERO s výstupem `4 × 8 × 7`. Výstupy i gradienty na třech skutečných vrstvách se rovněž shodují po bajtech. Evidence je v `runs/quic-leonardo-kernel-2026-12-09/`.
