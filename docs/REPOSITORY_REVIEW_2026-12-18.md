# Revize modularity a úklid OVLABu 0.2

18. 12. 2026 · Výchozí revize `83772e8` · Implementace navazuje na audit `c131450`

## Výsledek implementace

Aktualizováno 18. 12. 2026 po druhém kole kontrol. Části 1–7 níže zachycují původní audit. Čísla řádků a názvy starších souborů v těchto částech patří k výchozí revizi. Pro současné rozhraní platí [architektura OVLABu](../ARCHITECTURE.md).

| Oblast | Změna a ověření |
| --- | --- |
| Plánování | `e841a5b` omezuje sdílení kontrol Git zdrojů na jednu operaci. Samostatná změna zachovala kontrolní součet dry-run. Po všech úpravách plánování a dry-run s pěti projekty spustily celkem **100 procesů Gitu oproti 5 460**. Tři místní měření trvala 2,15 s, 2,32 s a 2,29 s oproti původním 11,75–11,89 s. Výsledek byl stabilní v rámci nové revize. Změny registru a balíčků ovlivňují identitu plánů mezi revizemi. |
| Závislosti | [Test architektury](../code/tests/unit/test_architecture.py) prošel nad 270 moduly ve 14 balíčcích. Ze 107 modulů hostitele není žádný v importním cyklu. Před opravou tvořilo 61 z 89 modulů jedinou cyklickou skupinu. Kontrola zahrnuje importy uvnitř funkcí, hranice poskytovatelů a deklarované závislosti. Dynamicky načítané pluginy ověřují samostatné integrační testy. |
| Rozhraní | Registr, získávání zdrojů a konfigurace jsou oddělené. CLI má sedm skupin. Výpočet plánu evaluace je společný pro Compose a další enginy. Reporty čtou ověřená data přes `ovlab_runner.evidence`. [ovlab-config](../code/packages/ovlab-config/) poskytuje YAML a validaci bez závislosti na tréninku či běhovém prostředí. |
| Trénink a kvantizace | Výběr trenéru a kontrola uložených dat jsou oddělené od služeb workflow. SDK popisuje formát a protokol, [standardní modul](../modules/quantization-standard/) provádí PTQ a QAT, plugin vlastní výběr vrstev a vstupy. Testy kontrolují i záměnu implementace a odmítnutí neúplných záznamů. |
| Rollouty | Poskytovatel deklaruje podporu GPU a diagnostiku rendereru. Rozpočty využívají explicitní údaje `ovlab.policy-evidence/v1`. Koordinátor rozhoduje o offline sestavení podle seznamu jednotek. Při úplné sadě klesl počet kontrol inventáře ze tří na dvě na jednotku. Zůstává ověření důkazů a kontrola při čtení stop. Před spuštěním živých workerů nad neúplnou sadou se kontrolují všechny hotové jednotky. |
| Úklid | Nová pravidla ignorují odvozené výstupy. Historické [výpisy prostředí](../deploy/environments/SNAPSHOTS.md) a [reference QuIC](../references/README.md) mají postup obnovy a ověřené součty. Devět vývojových repozitářů je mimo hlavní strom. Místní `external/` obsahuje ignorované odkazy a spravované zdroje. Výsledky experimentů ani checkpointy se neměnily. |

### Přechod mezi vývojovými revizemi

* Hostitel čte `ovlab.extensions/v1`. Vývojový registr lze vybrat pomocí `OVLAB_EXTENSION_REGISTRY` nebo umístit do `configs/extensions/registry.json`. Veřejné revize zůstávají v [registru](../plugins/registry.json). Interní katalog workeru `ovlab.runtime-catalog/v1` slouží jen pro uzamčený výběr.
* Obnova vyžaduje údaje o optimalizátoru a numerice. Plán musí jednoznačně určit trenéra a použitý protokol kvantizace. Pro sloučené váhy samotná norma nestačí. Ověření celého experimentu vyžaduje odpovídající `plan_sha256`. Při inventuře tento údaj chyběl ve 20 historických experimentech. Staré převodníky a jejich testy jsou v revizi `c131450`. [Postup pro staré formáty](../DATA_MANAGEMENT.md#archived-conversion-tools) zachovává originály a samostatné běhy.
* Při nasazení znovu sestavit dotčené balíčky a kontejnery včetně nového `ovlab-config`. Pro ověření společného vývojového stavu byly použity lokální projekty OpenVLA `b93371f`, OpenVLA support `3516e92`, OpenVLA QuIC `93cc47e` a LIBERO `195db49`. Těmto projektům odpovídá zdejší soukromý registr `configs/extensions/training-plugins.local.json`. Veřejné piny se mají změnit společně až při publikaci dostupných revizí.
* [Souhrn místních měření](measurements/local-qualification-20261210.json) uvádí SHA‑256 původních 16 souborů. [Záznam zdrojů](measurements/implementation-sources-20261212.json) uvádí původní revize a otisky souborů z prosincové revize tréninku. Oba záznamy umožňují kontrolu bez odkazů do osobních adresářů.

### Výsledky následných kontrol

Sady se překrývají. Čtyři oddělené části jednotkových testů pokryly všechny soubory pod `code/tests/unit`. Čísla z dalších řádků se k nim nepřičítají.

| Sada | Výsledek |
| --- | --- |
| Jednotkové testy | **2 135 prošlo**. Skupiny CLI 359 a 281, trénink a QuIC s PyTorch 327, ostatní oblasti 1 168. Jeden test identity resetu přeskočen se starou revizí LIBERO. S vývojovým pluginem prošel. |
| Čistý export revize `d6913ac` | **233 prošlo** přes [výchozí sadu CPU](../deploy/scripts/test-workspace.py) bez `external/`, privátních registrů, stažených zdrojů a přístupu k síti pro získávání závislostí. |
| Kontrakty a integrace | 68 prošlo. Dvě volitelné úlohy s reálným simulátorem LIBERO zůstaly vypnuté. |
| Vývojové repozitáře po přesunu | 213 prošlo včetně PTQ, QAT, obnovy, předání checkpointu a LIBERO. Kontrola tří modelových a benchmarkových projektů a tří standardních modulů prošla také v místním registru. |
| Workflow Studio a reporty | 89 testů v prostředí s Chromium a Matplotlib. Dalších 23 testů JavaScriptu v Node.js. |
| Kontejnery | [Transportní smoke](../deploy/scripts/transport-smoke.sh) spojil dva CPU kontejnery přes Unix socket s ukázkovou policy a benchmarkem. Ověřen běžný build i sestavení s lokálním ověřeným NumPy wheel. Oba kontejnery skončily s kódem 0. Compose odstranil vlastní kontejnery a svazek. |
| RTX 4090 | [Měření parity](../code/tests/manual/quantization_parity.py) s PyTorch 2.2.0 a CUDA 12.1 porovnalo kód před přesunem algoritmů z SDK (`d1539ef`) a novou implementaci. V 50 případech se shodlo všech 188 otisků. SHA‑256 obou JSON výstupů je `61e50a8d4f1d01a2898b7f01ce3a3853f9d6a68d638274863bed691151d6fb79`. Druhý pokus porovnal i gradienty pro 20 symetrických kombinací RTN/GPTQ a QAT při 2, 3, 4, 6 a 8 bitech a velikostech skupin 32 a 64. |

Měření na GPU používají malé syntetické vstupy. Celomodelovou reprodukci na A100, skutečné souběžné přidělování EGL na více GPU a párové běhy LIBERO je po změně balíčků potřeba znovu kvalifikovat v cílových obrazech. Dřívější výsledky z Leonarda jsou samostatná měření.

## Původní návrh

**Doporučuji začít opravou testů obnovy a izolací lokálních dat. Pak sjednotit registr a zpřísnit obnovu.** Největší měřitelný přínos pro rychlost má odstranění opakovaných kontrol týchž Git checkoutů. Největší riziko pro reprodukovatelnost představuje odvozování chybějících údajů ze současného prostředí.

Ve verzi 0.x můžeme stará rozhraní odstranit najednou v hostiteli, SDK i pluginech. Historické výsledky, původní revize a otisky mají hodnotu i po ukončení podpory daného formátu. Staré běhy půjde číst původní verzí z archivu. Nová verze má odmítnout neúplný vstup ještě před změnou modelu nebo zápisem do běhu.

## Rozsah a závěr

* Inventura všech 869 verzovaných souborů zahrnuje 453 souborů v `code/`, 128 v `references/`, 91 v `deploy/`, 79 v `modules/`, 56 v `examples/`, 29 v `docs/` a 33 jinde. Velikost obsahu v aktuálním stromu je 13 758 531 bajtů před kompresí. Historie Gitu se do ní nepočítá.
* Analýza syntaxe všech 242 Python souborů v `code/apps/*/src`, `code/packages/*/src` a `modules/*/src` pokryla 13 balíčků, 41 840 řádků a 2 017 funkcí. Z toho 17 souborů má alespoň 500 řádků a 28 funkcí alespoň 100. Délka pomáhá vyhledat místa k revizi. O rozdělení rozhoduje odpovědnost kódu.
* Mezi balíčky jsem ve staticky rozpoznatelných importech nenašel cyklus. Přímé importy na úrovni souborů jsou také bez cyklů. Po zahrnutí importů uvnitř funkcí tvoří **61 z 89 modulů `ovlab_benchctl` jednu silně souvislou komponentu**. Z každého z těchto modulů vede přes importy cesta ke všem ostatním ve skupině. U standardních reportů je to osm modulů a v policy SDK tři. To komplikuje izolované změny. Analýza nezachytí všechny dynamicky načítané pluginy a sama nedokazuje chybu při startu.
* Přímá závislost jádra na konkrétním modelovém balíčku se nepotvrdila. Zachovat oddělené balíčky, načítání přes manifesty, ověřování původu a oddělení plánování od výpočtu na GPU. Zbývající vazby jsou často v interpretaci dat, náhradních cestách a testech.

Odkazy na soubory bez cesty v části o hostiteli míří do [ovlab_benchctl](../code/apps/benchctl/src/ovlab_benchctl/). Zjištění v `external/` platí pro místní vývojové repozitáře, které hlavní Git nesleduje.

## 1. Opravit ověřování a oddělit osobní konfiguraci

### Obnova rolloutů a izolace registru

[Test pádu workeru](../code/tests/integration/test_rollout_recovery.py#L84) nahrazuje enkodér funkcí se dvěma argumenty. [Úložiště](../code/apps/runner/src/ovlab_runner/artifacts/rollout_units.py#L123) předává také `archive`, i když je hodnota `None`. Worker skončí s `TypeError` a kódem 1 dříve, než test vyvolá plánovaný pád s kódem 73. Chyba je potvrzená v testovací náhradě. Z tohoto selhání nelze vyvodit poruchu obnovy v produkci.

1. Přidat náhradě `*, archive=None` a předat argument skutečnému enkodéru. Parametrizovat test pro `files` a `packed`. Kontrolovat rozpracovaný soubor `0/trace.json` nebo `traces.zip`, chybějící platnou publikaci, opakování pouze nedokončené jednotky a shodu se sériovým během.
2. Ve [dvou testech izolace](../code/tests/integration/test_extension_isolation.py#L139) na řádcích 139 a 240 načíst dočasný registr v `registry_scope(root, {})`. Při nastaveném `OVLAB_EXTENSION_REGISTRY` jinak test používá cizí vstup z prostředí.
3. Rozšířit [CI](../.github/workflows/extension-contracts.yaml) o tyto testy, `test_rollout_offline.py` a `test_sif_staging.py`. Současný výběr šesti souborů může projít i s uvedenými chybami.

### Integrita plánu, checkpointy a reporty

* [Test vazby kvantizéru](../code/tests/unit/cli/test_workflow_checkpoints.py#L414) přepíše plán bez aktualizace jeho kontrolního součtu. [Ověření](../code/apps/benchctl/src/ovlab_benchctl/experiment_workflow.py#L893) změnu správně zamítne dříve, než dojde na chybějící či odlišný kvantizér. Rozdělit scénáře. Nejprve ověřit odmítnutí poškozeného plánu. Pro zbývající dvě kontroly vyrobit platný testovací plán s odpovídajícím `plan_sha256` a měnit pouze doklady tréninku.
* [Test lokálních revizí](../code/tests/unit/cli/test_checkpointing.py#L166) kopíruje osobní `configs/` a pak očekává adresář `configs/local/`. V čisté kopii se synchronizovanými pluginy chybí a všechny tři varianty spadnou na zápisu profilu. Vytvořit adresář ve fixture, kopírovat jen nezbytné společné vstupy.
* [Dva testy exportu](../code/tests/reporting/test_reports_exports.py#L446) na řádcích 446 a 656 při automatickém výběru vyžadují PNG a PDF i v prostředí bez Matplotlib. [Volba rendereru](../modules/reports-standard/src/ovlab_reports_standard/exports.py#L109) tam oprávněně vrací SVG. Pro testy PNG/PDF explicitně žádat Matplotlib a spouštět je v odpovídajícím prostředí. Pro minimální instalaci ověřovat SVG, identitu rendereru a seznam vynechaných grafů.

### Čistý checkout

[test.sh](../deploy/scripts/test.sh#L18) ještě před výběrem testů přes [test-extension-paths.py](../deploy/scripts/test-extension-paths.py#L11) načte manifesty všech registrovaných projektů. V čistém exportu bez `plugins/.cache` skončí už sběr jednotkových testů na chybějícím manifestu OpenVLA. [Fixture CLI](../code/tests/unit/cli/conftest.py) navíc vytváří pevný adresář `configs/.tests` přímo v checkoutu, takže dva souběžné běhy si překážejí.

* Výchozí lokální sada má používat verzované malé implementace pro CPU a samostatný kořen pod `tmp_path_factory`. Musí jít spustit bez sítě, synchronizace modelů, uživatelského registru a zápisů do checkoutu.
* Testy konkrétních modelů a benchmarků spouštět zvlášť s explicitními revizemi. Ve 42 testovacích souborech jsou zmínky o balíčcích OpenVLA, QuIC nebo LIBERO. Přesunout specifické testy algoritmů a adaptérů k vlastníkům. V OVLABu zachovat testy smluv, instalace samostatných balíčků, integrace a nezávislé srovnání výsledků.

### Workflow Studio

[Generátor](../deploy/scripts/build-workflow-catalog.py#L48) čte současně veřejné příklady a ignorované `experiments/`. Výsledek zapisuje do verzovaného [catalog.js](../code/apps/workflow-builder/catalog.js). V dočasné kopii jsem přidal fiktivní lokální recept a našel jej ve výstupu generátoru. U současného verzovaného souboru jsem přítomnost osobního receptu nezjistil. Čisté přegenerování se lišilo v `generated_at` a `source_sha256`.

* Veřejný katalog generovat deterministicky z verzovaných příkladů a určeného registru. Do distribuovaného souboru nevkládat absolutní cesty, osobní recepty ani chybové zprávy s cestami. V CI přidat lokální testovací recept a vyžadovat identický výstup s ním i bez něj.
* Osobní katalog vytvářet explicitním exportem celé samostatné aplikace do ignorovaného adresáře. [Spouštěč](../code/apps/benchctl/src/ovlab_benchctl/workflow_editor.py#L24) a [testy](../code/tests/workflow_builder/test_builder.py#L24) dnes vyžadují `catalog.js`. Jeho prosté odstranění z Gitu by porušilo start z čistého checkoutu.
* [core.js](../code/apps/workflow-builder/core.js#L89) a [app.js](../code/apps/workflow-builder/app.js#L137) rozlišují hlavně `full` a `peft`. Podporované kroky a omezení GPU přebírat z ověřeného plánu. Nepodporovaný krok PTQ nebo QAT explicitně odmítnout, pokud jej editor neumí beze změny zachovat při exportu.

## 2. Jeden registr a opakované použití ověřeného plánu

[extensions.py](../code/apps/benchctl/src/ovlab_benchctl/extensions.py#L212) a [policy_plugins.py](../code/apps/benchctl/src/ovlab_benchctl/policy_plugins.py#L58) mají dvě volby cesty k registru. Liší se i hledáním instalovaného `/usr/share/ovlab/extension-registry.json`. Projekce `registry_document()`, `extension_compat.py` a `plugin_projects.py` drží při životě starší reprezentace. Nápověda CLI a [configs/README.md](../configs/README.md#L42) ještě uvádějí původní lokální cestu.

### Měření na lokálním CPU

V exportu výchozí revize s kopiemi připnutých Git zdrojů jsem zopakoval scénář [testu Compose](../code/tests/unit/cli/test_deployment.py#L754). Po vytvoření fixture jsem přes `sys.addaudithook` spočítal `subprocess.Popen` pro Git a změřil `ComposeDeployment.plan()` a `run(dry_run=True)` pomocí `time.monotonic()`. Použil jsem profil `openvla`, renderer `egl` a `deploy/compose/.env.example`. Docker ani GPU se nespouštěly.

| Varianta, tři opakování | Procesy Gitu při plánování | Procesy Gitu při dry-run | Celkem za oba kroky |
| --- | ---: | ---: | ---: |
| Výchozí stav | 480 | 4 980 | 11,75–11,89 s |
| Diagnostická úprava v dočasné kopii | 25 | 25 | 2,00–2,10 s |

[Kontrola checkoutu](../code/apps/benchctl/src/ovlab_benchctl/extensions.py#L436) opakovaně ověřuje původ, HEAD a [stav souborů](../code/apps/benchctl/src/ovlab_benchctl/plugin_sources.py#L130). Pro pět adresářů proběhla 1 092krát. Při pokusu jsem v rámci každého ze dvou kroků znovu použil výsledek prvního ověření každého zdroje podle kořene, typu, URL a revize. Mezi kroky jsem uložené výsledky zahodil. Ve třetí dvojici běhů měl celý výstup dry-run po serializaci JSON se seřazenými klíči shodné SHA‑256 `7088fd23bbeab12ce67d7382b5f5bdc228565f38fcd41c01c212f822ad205ee2`.

Jde o místní diagnostiku na neměnných datech. Zrychlení přibližně **5,8×** platí pro tyto dva kroky. Nevypovídá o rychlosti inference, rolloutů ani o výkonu Leonarda. Provozní implementace musí ošetřit souběžnou změnu zdrojů.

### Ověření implementace kontroly zdrojů

Při plánování a při dry-run se ověření připnutého checkoutu sdílí mezi vnořenými čteními. Každá operace kontroluje původ, HEAD a změny souborů při prvním použití i před vrácením výsledku. Skutečné spuštění a získávání zdrojů nemohou převzít výsledek dřívějšího náhledu. Přímé čtení katalogu mimo plán provádí kontrolu při každém požadavku.

Tři lokální opakování stejného scénáře trvala 2,24 s, 2,09 s a 2,10 s. Místo 5 460 procesů Gitu vzniklo pokaždé 100, po 50 v každém kroku. Výstup měl ve všech opakováních původní SHA‑256. [Testy změny zdrojů](../code/tests/unit/test_source_checks.py) kontrolují i záměnu cesty, změnu originu, přidání ignorovaného souboru a ukončení plánu chybou.

### Cílová změna

1. Jediný `ExtensionCatalog` načte `ovlab.extensions/v1`. Zpřístupní pouze vybrané poskytovatele a jejich závislosti. Ověřený výběr včetně manifestů a otisků předá plánovači, sestavení balíčku, workerům a reportům.
2. V rámci jedné operace použít neměnný snímek. Na hranici spuštění či publikace zkontrolovat shodu se zdroji. Testy musí odhalit změnu HEAD, origin, manifestu, nesledovaných souborů i záměnu cesty odkazem. Počet kontrol má růst s počtem zvolených projektů a kontrolních bodů. Globální cache platná mezi příkazy by mohla skrýt změnu.
3. Současně převést generování Compose, běhový balíček, trénink, instalované obrazy, worker a CLI. Poté odstranit `ovlab.plugins/v1`, `ovlab.plugins/v2`, `ovlab.plugin/v1`, `OVLAB_PLUGIN_REGISTRY` a `configs/plugins/registry.json`. Zůstane `OVLAB_EXTENSION_REGISTRY`, `configs/extensions/registry.json` a veřejný [registr](../plugins/registry.json). Zachovat validaci verze API každého poskytovatele.

| Projekt | Výchozí revize v registru | Místní vývojová revize |
| --- | --- | --- |
| OpenVLA | `1af61a1` | `4be0eb1` |
| OpenVLA QuIC | `599d010` | `7079d7b` |
| LIBERO | `23c0665` | `392fd06` |

Místní trénink používá i sdílenou podporu OpenVLA `bd27256`. Před změnou veřejného registru ověřit dostupnost všech revizí a jejich manifestů z nového checkoutu. Integrační běh musí fungovat bez `configs/extensions/training-plugins.local.json` a lokálních úprav manifestů.

**Ověřený problém s původem importů.** V prostředí `openvla-quic` s PyTorch 2.2.0 se načetl `quic_petf` z vývojového checkoutu a `quic_petf_vla` 0.1.0 z instalovaných balíčků. Chyběla funkce `use_compound_application` a část testů s konvolucemi narazila na odlišné API. Ve stejném výběru 19 souborů s testy QuIC a tréninku na CPU jsem změnil pouze zdroje obou Python importů.

| `openvla-quic` | `quic-peft-vla` | Výsledek |
| --- | --- | --- |
| Vývojová revize `9e0288c` | Instalovaný balíček 0.1.0 | 173 prošlo, 6 selhalo |
| Vývojová revize `9e0288c` | Vývojová revize `7aa4904` | 179 prošlo |
| Veřejný manifest `cca67fa` | Veřejný manifest `e727b31` | 179 prošlo |

Shodný počet úspěšných testů nedokládá bitovou shodu výstupů obou revizí. Všechny tři běhy používaly výchozí registr OVLABu. Pro integrační testy připravovat všechny potřebné zdroje z jednoho manifestu a před výpočtem ověřit, odkud se skutečně importovaly. Přidat případ s konfliktní instalací v `site-packages`. Nespoléhat jen na verzi balíčku.

## 3. Zrušit implicitní kompatibilitu při obnově

| Místo | Zjištění | Požadavek další verze |
| --- | --- | --- |
| [training_torch.py](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/training_torch.py#L153) | SDK je standardně přísné. Místní `ovlab-openvla-support/src/ovlab_openvla_training/training_recovery.py` na řádku 28 zapíná `allow_legacy_layout=True`. Chybějí-li obě pole, část kontrol rozložení optimalizátoru a numeriky se přeskočí. Kontrola kurzoru zůstává aktivní. | Odstranit přepínač na obou stranách. Vyžadovat `optimizer_layout` i `numerics` a ověřit je před zápisem prvního tenzoru. Testovat každé chybějící pole zvlášť, obě současně a změnu pořadí parametrů. |
| [affine_int4.py](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/affine_int4.py#L167) | `validate_merged_identity` přijímá ve výchozím stavu `legacy-norm-only`. Vývojový QuIC používá tuto cestu při inspekci v `derived_training.py` na řádku 172 a přísnější ověření na řádku 420. | Stejný požadavek na kompletní otisky vah a kontrolního výstupu při inspekci, publikaci i načtení. Dvě různá pole se stejnou normou se musejí rozlišit. |
| [training_plugins.py](../code/apps/benchctl/src/ovlab_benchctl/training_plugins.py#L68) | Plán bez identifikace trenéru může dostat jediného instalovaného poskytovatele. | Vyžadovat jednoznačnou identitu z uloženého plánu i na stroji s jediným pluginem. |
| [training_quantization.py](../code/apps/benchctl/src/ovlab_benchctl/training_quantization.py#L93) a [quantization_module.py](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/quantization_module.py#L111) | Nový plán vyžaduje protokol, starší uložená definice může mít `protocol=None` a obejít ověření metod. | Vyžadovat ověřitelný protokol při plánování i načtení. Otestovat neúplný modul bez spuštění výpočtu. |
| [rollout_assembly.py](../code/apps/benchctl/src/ovlab_benchctl/rollout_assembly.py#L48) | Chybějící údaje o schopnostech starších workerů může doplnit dnešní deklarace. | Při offline sestavení použít úplné uložené údaje, ověřit shodu všech jednotek a odmítnout neúplný záznam. Úplná data musí jít znovu sestavit bez načtení modelu. |

Novou verzi zařadit pouze u skutečně změněných formátů. Verze balíčku, schématu dokumentu a API pluginu mají samostatný význam. Ponechat vyjednání schopností, kontroly otisků a explicitní diagnostiku nepodporované verze. Nevyplňovat chybějící historická data dnešními hodnotami.

## 4. Vrátit odpovědnosti vlastníkům

### Kvantizace a trénink

Podle [plánu kvantizačních modulů](QUANTIZATION_MODULES_PLAN.md) má jít algoritmus propojit s libovolným podporovaným modelem. Dnes [standardní modul](../modules/quantization-standard/src/ovlab_quantization_standard/plugin.py#L58) pro symetrickou cestu volá zpět do [quantization.py](../code/packages/ovlab-policy-sdk/src/ovlab_policy_sdk/quantization.py#L209) a `qat.py` v SDK. Ve vývojovém pluginu OpenVLA navíc `ptq.py` na řádcích 182–188 a `qat_training.py` na řádcích 19–22 a 55–58 umějí zvolit algoritmus přímo při chybějícím poskytovateli. QuIC už na odpovídající cestě poskytovatele vyžaduje.

| Vlastník | Co do něj patří |
| --- | --- |
| Hostitel OVLAB | Výběr a uzamčení poskytovatele, vazba `checkpoint_from`, plán závislostí, orchestrace, rozdělení zdrojů a publikace. |
| Sdílené SDK a jádro | Protokoly, formáty a geometrie vah, validace, deterministické pořadí dat, kurzor, obnova, plán LR, evidence norem a identita artefaktů. Společné čtení formátu musí fungovat bez importu konkrétního algoritmu. |
| Kvantizační modul | Symetrické i asymetrické algoritmy RTN, GPTQ a AWQ v podporovaných kombinacích, výpočty kalibrace, pravidla zaokrouhlení, simulace kvantizace při QAT, průchod gradientu a opětovné kódování. |
| Plugin modelu | Výběr a pořadí vrstev, vstupy kalibrace, forward, aplikace vah a adaptérů, modelově specifický loss, význam akcí a validačních metrik. |

Přesunout výpočet symetrické cesty do `modules/quantization-standard` a pro PTQ i QAT vyžadovat vybraný modul. V SDK nahradit výjimku `method == "awq"` deklarací požadavků formátu. [Závislost na policy SDK](../modules/quantization-standard/pyproject.toml) má dnes neomezenou verzi. Stanovit testovaný rozsah při vydání změněného rozhraní.

**Ověření** má pokrýt malý model a druhý kvantizační modul bez OpenVLA i odmítnutí nepodporované kombinace. Na stejném vstupu porovnat kódy a škály po jednotlivých vrstvách, gradienty a export QAT. Poté zopakovat řetězec PEFT → PTQ → QAT → evaluace včetně přerušení a načtení přes `checkpoint_from`. U porovnání na jiném zařízení uvést rozsah numerické shody samostatně.

### Benchmark, runner a reporty

* [benchmark_plugins.py](../code/apps/benchctl/src/ovlab_benchctl/benchmark_plugins.py#L115) při odvození identity filtruje `renderer.device_id` a `override_source` i u cizích benchmarků. Při chybějící metodě `worker_environment` odvozuje přidělení ze staršího nastavení. Nechat hostiteli rezervaci GPU, omezení proměnných prostředí a kontrolu vědeckého otisku. Plugin explicitně určí provozní údaje o umístění a ověří vlastní renderer. Více workerů s požadavkem na GPU povolit jen s deklarovanou podporou. Testovat LIBERO na dvou GPU a druhý syntetický benchmark s jinou strukturou metadat i variantu bez GPU.
* [rollout_budget.py](../code/apps/benchctl/src/ovlab_benchctl/rollout_budget.py#L35) hledá identitu a zařízení na několika cestách v metadatech. [historical_metadata.py](../code/apps/runner/src/ovlab_runner/historical_metadata.py) zná názvy LIBERO. Nahradit dohady verzovanými údaji poskytovatele. Diagnostiku konkrétních rendererů, např. `llvmpipe`, generovat jednou u zdroje a přenášet jako údaj pro report.
* Standardní reporty používají přímo interní části runneru pro čtení a rozložení dat. Vystavit úzké veřejné rozhraní pro ověřené čtení běhu. Runner ponechat vlastníkem kanonických výstupů, párování řídit identitou úlohy, epizody, seedu a počátečního stavu. `files` a `packed` jsou dva platné způsoby uložení. Zachovat jejich shodné vědecké výsledky a kontrolu poškozených vstupů.
* Profilovat opakované čtení inventáře mezi koordinátorem, kontrolou důkazů a sestavením kanonického běhu. U neměnných publikovaných jednotek lze předávat už ověřený výsledek v jedné operaci. Samostatná obnova musí změnu nebo poškození souboru znovu odhalit.

### CLI a nasazení

[cli.py](../code/apps/benchctl/src/ovlab_benchctl/cli.py) má 1 810 řádků. Parser zabírá 478 a dispatch 485 řádků. [report_launch.py](../code/apps/benchctl/src/ovlab_benchctl/report_launch.py#L271) a [module_execution.py](../code/apps/benchctl/src/ovlab_benchctl/module_execution.py#L255) importují soukromé funkce CLI. [EngineEvaluation](../code/apps/benchctl/src/ovlab_benchctl/evaluation_execution.py#L60) dědí z `ComposeDeployment`, který v [run()](../code/apps/benchctl/src/ovlab_benchctl/deployment.py#L889) deleguje zpět na `EngineEvaluation`.

1. Rozdělit CLI podle skupin příkazů. Každá registruje argumenty a zpracování příkazu. Klasifikaci chyb, strukturu výsledku a protokol workeru umístit mimo přepínače CLI. Zrušit zpětné importy do `cli.py`. V [shellovém spouštěči](../ovlab) ponechat výběr prostředí a bezpečné spuštění. Pravidla pro datové operace definovat jednou a otestovat izolaci sítě a práva zápisu.
2. Připravit společný plán evaluace. Compose a samostatné enginy jej mají provádět jako rovnocenné implementace. Oddělit sestavení a kontrolu balíčku, spuštění, obnovu a publikaci. Zachovat stejnou vědeckou identitu při změně povoleného provozního nastavení.
3. V CI ověřovat zakázané směry importů včetně lokálních importů ve funkcích. SDK nesmí importovat aplikaci ani konkrétní modul, runner nesmí importovat modelový plugin, implementace enginů nesmí importovat CLI. Import řídicí části musí fungovat bez PyTorch a bez pluginů.

## 5. Co odstranit ze zdrojů

### Malý samostatný úklid

| Kandidát | Rozsah a kontrola před odstraněním |
| --- | --- |
| Sedm zbytečných `.gitkeep` | `code/apps/runner`, `code/tests/{contract,integration,unit}` a `deploy/{compose,docker,scripts}` obsahují jiné sledované soubory. Osmý v `code/apps/playground-ui` drží pouze prázdnou složku pro [plán](PLAYGROUND.md). Může zmizet, pokud záměr zůstane v dokumentaci. |
| `.gitattributes` | Jediné pravidlo je výjimka pro `external/openvla-quic.migration.patch`. Soubor zde chybí a celý adresář je lokální. Zrušit pravidlo spolu se souborem, pokud tento způsob distribuce patche skončil. |
| [checkpointing.py](../code/apps/benchctl/src/ovlab_benchctl/checkpointing.py#L151) | `_merge`, `_inside` a `_composed` bez nalezených externích volání. První má jen vlastní rekurzi. Ponechat aktivní společné skládání konfigurací a validaci kořenových cest. |
| [data_management.py](../code/apps/benchctl/src/ovlab_benchctl/data_management.py#L288) | Privátní `DataManager._run_reference`. Otestovat víceznačné ID, symbolické odkazy a archivaci. |
| [derived.py](../modules/reports-standard/src/ovlab_reports_standard/derived.py#L996), [training_derived.py](../modules/reports-standard/src/ovlab_reports_standard/training_derived.py#L177) a [exports.py](../modules/reports-standard/src/ovlab_reports_standard/exports.py#L662) | Funkce `_render_html`, `_html` a `_outcome_value`. Aktivní `_chart_svg` volá export v režimu bez Matplotlib. Zachovat jej včetně testů. |
| Alias v [CLI](../code/apps/benchctl/src/ovlab_benchctl/cli.py#L412) | Zrušit pouze starou větev `legacy_export_id` pro skupinový export. Jiné příkazy používají vlastní platný parametr `--export`. |

### Úklid vyžadující koordinovanou změnu

* **Dynamické náhrady importů.** Odstranit `extension_symbol` a přesměrování přes `__getattr__` v `training_quic.py`, `quic_experiments.py`, `training_evidence.py`, `training_data.py`, `training_runs.py` a `checkpoint_preparation.py`. Převést spotřebitele i testy na veřejné SDK nebo vlastní plugin. Zachovat skutečnou správu běhů a vstupní bod přípravy checkpointů. U `training_errors.py` a `training_identity.py` zrušit řetězení `import *`.
* **Duplicitní pravidla.** `config_bundle.py` a `resolver.py` obsahují shodné tělo `_merge`. Totéž platí pro `exact_type` v `schema.py` a SDK `validation.py`. Sdílet jen funkce se stejnou sémantikou. U serializace pro otisky nejdřív přidat referenční testy pro Unicode, koncový nový řádek a nečíselné hodnoty. `ovlab_core/artifact_identity.py`, `ovlab_runner/canonical_readers.py` a registr dnes používají různé konvence. Plošné sjednocení by mohlo změnit identitu existujících výsledků.
* **Šablony reportů.** Po odstranění volání Jinja2 prověřit balené `report_assets/templates/benchmark/{run,task}-v1.html`, `report_assets/static/style.css` a podporu lokálních šablon. [Seznam aktiv](../modules/reports-standard/src/ovlab_reports_standard/plugin.py#L164) počítá otisk každého souboru v adresáři. Odstranění mění identitu modulu. Současně upravit profily, dokumentaci, balíček, uzamčené závislosti a štítky Dockerfile.reporting. Zachovat dashboard, SVG i podporu PNG/PDF. Ověřit stránku v prohlížeči a znovu sestavit samostatný balíček.
* **Migrace běhů.** `experiment_migration.py` má 593 řádků a větev `migration_only` ovlivňuje i ověřování workflow. Před vyřazením společně inventarizovat staré kořeny v `training_runs.py`, `run_references.py`, `data_management.py` a `report_launch.py`. Historický převodník a skript `deploy/scripts/migrate-checkpoint-layout.py` lze ponechat v původní revizi. Vyřadit jen formáty bez aktivního producenta. Zachovat podporovanou práci se samostatným během a párová srovnání.
* **Dokumentace.** Kontrola relativních odkazů ve verzovaných Markdown souborech mimo historické reference našla 28 odkazů na 23 cílů mimo čistý strom. Jde o [HPC_EXECUTION.md](HPC_EXECUTION.md), [QUANTIZATION_MODULES_PLAN.md](QUANTIZATION_MODULES_PLAN.md) a [TRAINING_IMPLEMENTATION_REVIEW.md](TRAINING_IMPLEMENTATION_REVIEW.md). Lokální měření nahradit malým ověřitelným souhrnem v `docs/measurements/`, zdroje pluginů odkázat na příslušnou revizi. [Manuální instalace](../code/tests/manual/policy_services/openvla/INSTRUCTION.md#L18) i [smoke skript](../code/tests/manual/policy_services/openvla/smoke_inference.py#L58) odkazují na neexistující `deploy/environments/openvla/constraints.txt`. Ověřit správné prostředí s vlastníkem pluginu. Automatická záměna za omezení pro LoRA není podložená.

## 6. Co má být v Gitu, v archivu a v ignoru

Výstup `git ls-files -ci --exclude-standard` byl prázdný. Současný [.gitignore](../.gitignore) už vynechává výstupy experimentů, privátní konfiguraci, lokální repozitáře, dočasné plány Compose, prostředí a cache. Samotné doplnění pravidla nevyřadí dříve sledované soubory.

| Umístění | Doporučení |
| --- | --- |
| `config/`, `configs/README.md`, `experiments/README.md`, `examples/`, `plugins/registry.json` | Zachovat verzované výchozí hodnoty, dokumentaci osobního prostoru, vzory a registr. Zachovat pravidla pro ostatní lokální soubory v `configs/` a `experiments/`. |
| `deploy/locks/`, zámky modulů, manifesty, ověřené recepty prostředí, testovací data a `docs/measurements/` | Zachovat. Nezavádět plošné výjimky pro JSON, YAML, CSV, zámky nebo binární přípony používané ve fixture. |
| `deploy/environments/*/snapshots/` | 48 souborů zabírá 7 574 158 bajtů, tedy 55,1 % obsahu aktuálního stromu. Z toho čtyři `pip-inspect.json` zabírají 7 217 796 bajtů. Nejdříve oddělit přenosné recepty, informace o původu a výsledky ověření. Surové výpisy archivovat pod SHA‑256, otestovat obnovu a teprve poté vyřadit z indexu. Tím se nezmenší stará historie Gitu. |
| `references/compound-peft/` | 125 historických souborů s původem a kontrolním seznamem. Používá je [test příjmu zdrojů](../code/tests/unit/policies/openvla_quic/test_source_intake.py). Přesunout s testem k vlastníku QuIC nebo do ověřeného archivu. Do té doby ponechat v Gitu včetně původu a součtů. |
| `code/apps/workflow-builder/catalog.js` | Zachovat bezpečný veřejný katalog, případně distribuovat celý sestavený balíček. Soukromý export ukládat odděleně. |

Navrhovaný doplněk pro výstupy generované v kořeni projektu. První dva řádky nahrazují nynější `runs/*` a `lab/reports/*`. Nové adresáře pro exporty přidat až při zavedení příslušného cíle.

```gitignore
/runs/
/lab/reports/
/wandb/
/slurm-*.out
/slurm-*.err
/coverage.xml
/test-results/
/playwright-report/
/code/apps/workflow-builder/.generated/
```

Pravidlo `/deploy/environments/*/snapshots/` zapnout až po oddělení a archivaci potřebných podkladů. V [Docker kontextu](../.dockerignore) navíc `!external/**` zpřístupňuje lokální stromy přímým sestavením z kořene, například [transportnímu smoke testu](../deploy/scripts/transport-smoke.sh#L7). Použít minimální kontext s explicitními vstupy, ověřit funkčnost sestavení pluginů. Pravidla Gitu a Dockeru mají odlišný účel.

### Lokální prostor na disku

* `runs/` zabírá přibližně 38 GiB a už je ignorovaný. Z toho 30 GiB připadá na `quantization-offline-2026-12-10/`, 3,6 GiB na `offline-phase4/` a 3,5 GiB na `karolina-qualification-2026-12-10/`.
* U 19 velkých souborů jsem zkontroloval velikost, SHA‑256 a fyzickou identitu souborů. Dvě skupiny mají po čtyřech cestách, ale jen po dvou různých inodech. Pro `q4g` a `q4a` se obsah původního PTQ overlay shoduje s příslušným souborem v `h3-workflow-local/qat-worker-*/staging-checkpoints/final/weights-or-adapter/overlay/`. Prefixy SHA‑256 jsou `7dd7b7e100` a `ac2a68c243`. Maximální odhad další úspory činí **7 623 306 112 bajtů, tedy 7,10 GiB**. Již sdílené pevné odkazy jsou započtené jen jednou.
* Při budoucí archivaci deduplikovat pouze neměnný obsah. Zachovat samostatné identity, manifesty a výsledky PTQ a QAT. Ověřit opětovné načtení obou variant, než se odstraní pracovní kopie. Sdílený zapisovatelný soubor by mohl porušit oba experimenty.
* `.ovlab-env/` má přibližně 647 MiB, `plugins/.cache/` 8,7 MiB. Obnovitelnost ověřit před úklidem, zvlášť pro práci bez sítě. `external/` obsahuje devět samostatných repozitářů. Čtyři používají data z `.git/modules/external/`. Lokální větve `openvla-quic` a `quic-peft-vla` byly každá tři commity před lokálně evidovaným upstreamem. Tyto stromy i příslušná Git metadata ponechat. Plošné čištění ignorovaných souborů by ohrozilo zdroje i výsledky.

## 7. Výsledky kontroly a pořadí prací

Testy proběhly lokálně na CPU. Výchozí stav jsem kontroloval na revizi `83772e8` s Pythonem 3.10. Změny testů, experiment s kontrolou zdrojů a odebrání funkcí proběhly pouze v dočasných kopiích. Sady se překrývají, jejich počty se nesčítají.

| Kontrola | Výsledek a interpretace |
| --- | --- |
| Výběr ze stávajícího CI v čistém exportu s ukázkovým registrem | 103 prošlo po povolení lokálních socketů. Test `core.test.cjs` přes Node.js také prošel. |
| Celé `code/tests/unit` v pracovním prostředí `ovlab-tester` | Pytest hlásil 1 855 úspěchů, 58 přeskočení, 18 selhání a 4 chyby při přípravě. Všech 21 případů závislých na socketech prošlo při opakování s povoleným lokálním spojením. Zbývá selhání testu vazby kvantizéru. Přeskočené případy zahrnují chybějící PyTorch a verzi LIBERO bez identity resetu. |
| Trénink a QuIC v prostředí s PyTorch | Obě konzistentní dvojice zdrojů prošly všemi 179 testy ve vybraných 19 souborech. |
| Obnova, izolace, offline sestavení a staging SIF | S výchozím registrem prošlo 34 z 35, s ukázkovým registrem 32 z 35. Po úpravě testovacích náhrad a izolaci registru v dočasné kopii prošlo s ukázkovým registrem všech 35 při testu pádu v režimu `files` a všech 35 i v režimu `packed`. |
| Ověření plánu a PNG/PDF | Po opravě testovacích dat pro otisk plánu a zpřístupnění Matplotlib 3.10.9 prošly všechny tři původně selhávající případy. |
| Zkušební odstranění sedmi funkcí v části 5 | Odstraněno 110 řádků v dočasné kopii. S opravou dočasného adresáře pro profil a Matplotlib prošlo 145 testů checkpointů, správy dat, reportů a exportů. Před odebráním souborů šablon samostatně ověřit uživatelské šablony a zobrazení v prohlížeči. |
| Návrh pravidel ignorování | Ověřeno přes `git check-ignore` v dočasném repozitáři. Výstupy jsou ignorované, veřejné recepty, registr, README a katalog zůstávají dostupné. |

### Doporučené samostatné změny

1. **Ověření a lokální vstupy.** Opravit testy z části 1, vyřešit výběr původu importů, přidat minimální CI bez modelů a oddělit osobní katalog. Podmínkou je opakovatelný běh v čistém checkoutu i s konfliktním prostředím.
2. **Malý úklid.** Odstranit potvrzené nepoužívané funkce a prázdné zástupné soubory. Samostatně přidat cílená pravidla ignorování. Zkontrolovat změnu obsahu distribuovaných balíčků.
3. **Registr a start.** Zavést jediný katalog a opakovat stejnou zkoušku s pěti checkouty. Podmínkou je shodný plán, prokazatelně méně procesů Gitu a odmítnutí změny zdrojů před spuštěním.
4. **Zpřísnění formátů a SDK.** Odstranit staré vstupy v koordinované verzi, ověřit obnovu a přenést výpočet kvantizace do modulu. Srovnat výstupy a stav po přerušení na pevných vstupech.
5. **Rozdělení hostitele a hranice pluginů.** Oddělit CLI, plánování a backendy. Ověřit více workerů, offline sestavení a párování výsledků na různých implementacích.
6. **Archiv a dokumentace.** Pořadí je inventura, kontrolní součty, ověřená obnova, aktualizace odkazů a až nakonec vyřazení původních kopií. Staré výpisy prostředí ani výsledky běhů nemazat bez ověřeného archivu.
