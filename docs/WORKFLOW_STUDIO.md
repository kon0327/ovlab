# OVLAB Workflow Studio: popis a vize

Stav k 18. 12. 2026. Technický plán, změny OVLABu a fáze jsou v
[WORKFLOW_STUDIO_PLAN.md](WORKFLOW_STUDIO_PLAN.md). Tento dokument říká, co
Studio je, proč vzniká a kam má dojít.

## 1. Co je Workflow Studio

Workflow Studio je grafické prostředí, ve kterém se experiment OVLABu sestaví,
zkontroluje, spustí a vyhodnotí na jednom místě. Uživatel skládá schéma z bloků:

- **model** s volitelnými vnitřními bloky (adaptér, kvantizace),
- **benchmark** s úlohami, protokolem, metrikami a reportem,
- **cíl běhu**: kde a s jakými zdroji experiment poběží.

Schéma se převede na běžné workflow YAML a spustí se stejným příkazem
`ovlab run`, jaký použije i příkazová řádka.

Příkaz `./ovlab editor` otevře editor pro práci offline. Příkaz
`./ovlab editor --serve` přidá plánování, spuštění a sledování lokálních běhů.
[Implementace a ověření](WORKFLOW_STUDIO_IMPLEMENTATION.md) popisují vazby
na současný OVLAB a zbývající testy na konkrétním hardwaru.

## 2. Proč

OVLAB umí trénink, předání checkpointu, evaluaci, metriky i reporty a běží na
Dockeru, Apptaineru i na clusteru. Ovládá se ale ručně psaným YAML a několika
příkazy v terminálu:

- Jeden experiment je rozptýlený mezi YAML experimentu, proměnné prostředí,
  lokální profil a argumenty příkazu. Místo spuštění se mění jinak než
  samotný experiment.
- Zda model sedí k benchmarku, se často zjistí až po startu kontejnerů.
- Průběh se sleduje v logu a na disku. Běh se zrušit ani obnovit z grafického
  rozhraní nedá.
- Porovnání více modelů nebo kvantizací znamená psát a spouštět více YAML.

Studio má tyto kroky zkrátit, aniž by se vzdalo reprodukovatelnosti, na které
OVLAB stojí.

## 3. Vize

> Od nápadu k ověřenému výsledku na jednom plátně: nahodím model, připojím
> benchmark, vyberu, kde to poběží, a vidím, co se děje. Hotový experiment mohu
> přesně zopakovat z příkazové řádky.

Čtyři situace, které má Studio pokrýt:

1. **Porovnání kvantizací.** Jeden model, tři varianty (`none`, `8bit`, `4bit`),
   jeden benchmark. Studio vytvoří tři evaluace a společný srovnávací report.
2. **Trénink a evaluace adaptéru.** Do modelu se vloží blok adaptéru s
   volbou „natrénovat nový“. Studio naváže evaluaci na výsledný checkpoint.
3. **Stejný experiment na jiném stroji.** Mění se jen blok cíle: pracovní
   stanice, externí endpoint modelu, později cluster. Vědecká identita
   experimentu zůstává stejná.
4. **Obnova po výpadku.** Přerušený běh lze znovu otevřít, dokončené fáze se
   ověří a spustí se jen to, co chybí.

## 4. Jak to vypadá

```text
┌─ MODEL: OpenVLA QuIC ──────┐      ┌─ BENCHMARK: LIBERO-10 ─┐      ┌─ CÍL BĚHU ─────────┐
│ checkpoint  openvla-7b-…   │      │ úlohy     0, 3, 7      │      │ workstation        │
│ ┌ adaptér ───────────────┐ │      │ rollouty  50   seed 42 │      │ engine   Docker    │
│ │ trénovat │ použít hotový│ ●─────▶│ metriky   standard     ●─────▶│ GPU      0         │
│ └────────────────────────┘ │      │ report    standard     │      │ VRAM     ≥ 18 GiB  │
│ ┌ kvantizace: none ──────┐ │      └────────────────────────┘      └────────────────────┘
└────────────────────────────┘
┌─ MODEL: OpenVLA OFT ───────┐ ●────▶ (stejný benchmark)  → srovnávací report
└────────────────────────────┘
```

- **Spojení modelu s benchmarkem** je jedna evaluace. Více modelů do jednoho
  benchmarku je srovnání. Seznam hodnot ve slotu rozvine jeden běh na hodnotu.
- **Kontrola před startem.** Na spojení se zobrazí, zda model s benchmarkem
  souhlasí (kamery, akce, metriky) a zda je dost volné paměti GPU.
- **Panel běhu** ukazuje plán, čekání na GPU, postup po fázích a epizodách,
  křivku ztráty při tréninku a log. Z něj se běh zruší nebo obnoví a otevře se
  report.
- **Strom konfigurace zůstává** jako pokročilý pohled. Blokový pohled je
  výchozí. YAML, který se do bloků nevejde bez ztráty, se otevře jako strom.

## 5. Principy

1. **Formát experimentu se nemění.** Bloky jsou pohled, který vytváří workflow
   YAML (`ovlab.experiment/v1`). Studio nemá vlastní formát výsledků.
2. **Co se měří, a kde to běží, jsou dva dokumenty.** Umístění běhu nemění
   vědecký hash.
3. **Schopnosti patří OVLABu, ne rozhraní.** Co umí Studio, umí i příkazová
   řádka. Chybí-li schopnost, rozšiřuje se OVLAB, rozhraní ji nenahrazuje.
4. **Žádný tichý návrat k jinému nastavení.** Co nelze splnit, se odmítne i s
   důvodem.
5. **Běh přežije prohlížeč.** Zavření záložky ani restart serveru běh nezastaví.
6. **Co UI nabízí, deklarují pluginy.** Volby a omezení bloků pocházejí z
   manifestů pluginů a modulů, ne z pravidel zapsaných v editoru.

## 6. Čím Studio není

- **Není náhradou příkazové řádky.** Je to druhé rozhraní nad stejným jádrem.
- **Není hostovaná služba pro více uživatelů.** Server běží lokálně na
  `127.0.0.1`, bez účtů a bez ukládání přihlašovacích údajů.
- **Nemění důkazy ani reporty.** Kanonické běhy a reporty vznikají stejně jako
  dnes. Studio je jen spouští a zobrazuje.
- **Není 3D sandbox.** Interaktivní prostředí pro zkoumání modelů je samostatný
  návrh, [Playground](PLAYGROUND.md). Mohl by později sdílet server a blok
  modelu.

## 7. Kde jsme

| Schopnost | Stav |
| --- | --- |
| Statický editor stromu, export YAML a kontroly v prohlížeči | Hotovo |
| Navázání workflow po přerušení (`ovlab run --resume`) | CLI i panel Run |
| Přidělování GPU fázím (`--gpu-pool`) | Hotovo v CLI, ve Studiu chybí ovládání |
| Více workerů pro jednu evaluaci (`--rollout-workers`) | Hotovo v CLI pro TCP, ve Studiu chybí ovládání |
| Dokument cíle běhu a `--target` | Lokální Compose a engines, volitelně jedna GPU |
| Spuštění na pozadí a příkazy `jobs` | CLI i lokální server |
| Kontrola kompatibility modelu s benchmarkem při plánování workflow | Plánovač kontroluje každou spouštěnou evaluaci |
| Kontrola volné VRAM před startem | Ověřeno na fyzické GPU pro přípustný i příliš vysoký požadavek |
| Odkaz na už natrénovaný checkpoint v evaluaci | `config.evaluate.checkpoint` s kontrolou původu |
| Popis bloků v manifestech pluginů | Katalog čte deklarované schopnosti a volitelnou sekci `studio` |
| Lokální server a tlačítko Spustit | `ovlab editor --serve` a Run |
| Odeslání do Slurmu | Příkaz `ovlab slurm submit` je v CLI, cíl ve Studiu je odložen |
| Tvrdý limit VRAM | Odloženo |

Editor podporuje kvantizaci při inferenci. Pro PTQ, QAT a vstupy
`config.train.checkpoint_from` použijte přímo `ovlab run WORKFLOW --plan`.

## 8. Cesta k vizi

**První verze** má tři kroky. Každý skončí použitelným nástrojem.

| Krok | Výsledek |
| --- | --- |
| 0. Tlačítko Spustit | Ze současného editoru se experiment naplánuje, spustí, sleduje a zruší. Server běží lokálně, jeden job najednou. |
| 1. Bloky pro evaluaci | Model, benchmark a cíl jako výchozí pohled, kontrola kompatibility na spojení a kontrola volné VRAM. |
| 2. Trénink a srovnání | Adaptér ve slotu modelu, výběr hotového checkpointu, srovnání více modelů a variant, obnova běhu. |

**Poté**, v tomto pořadí podle potřeby: ovládání více GPU a workerů ve Studiu
včetně kvalifikace na fyzických GPU, cíle pro Slurm (Leonardo) a případně
vynucený limit VRAM.

## 9. Kdy je to hotové

První verze je splněna, když:

- CPU ukázka poběží z prohlížeče se stejným vědeckým hashem jako z příkazové
  řádky;
- zrušení běhu nezanechá kontejnery ani procesy na GPU;
- experiment poskládaný z bloků dá stejný přeložený plán jako dnešní ukázkové
  YAML (`openvla-eval`, `plugin-pipeline-smoke`);
- nekompatibilní dvojice modelu a benchmarku nebo nedostatek volné VRAM se
  odmítnou před spuštěním;
- tracked příklady po všech změnách zachovají své vědecké hashe;
- porovnání dvou modelů vytvoří společný srovnávací report.

## 10. Rizika

- **Bloky nevyjádří každý strom.** Strom zůstává a bloky otevřou jen tvary, které
  umí zapsat zpět beze ztráty.
- **Změna hashe bez povšimnutí.** Popis bloků v manifestech nesmí vstoupit do
  hashovaného popisu pluginu. Každý krok porovná hashe ukázek.
- **Kód, na kterém plán staví, se mění.** Probíhající práce na spouštění a
  plánování workflow mohou plán zastarat. Před každým krokem se plán porovná s
  kódem.
- **Spuštění z prohlížeče je spuštění kódu.** Server proto naslouchá jen lokálně,
  vyžaduje token a kontroluje `Host` a `Origin`. Cesty ke spustitelným souborům
  přijímá jen z dokumentů cíle na disku.

## 11. Související dokumenty

- [WORKFLOW_STUDIO_PLAN.md](WORKFLOW_STUDIO_PLAN.md): technický plán, změny
  OVLABu O1–O11, fáze a rozhodnutí.
- [Editor](../code/apps/workflow-builder/README.md): současný statický editor.
- [Návod k CLI](../code/apps/benchctl/CLI_README.md#resume-a-workflow-and-distribute-evaluation):
  navázání workflow, GPU pool a rollout workery.
- [EXPERIMENT_WORKFLOW.md](EXPERIMENT_WORKFLOW.md): formát workflow.
- [EXECUTION_BACKENDS.md](EXECUTION_BACKENDS.md), [HPC_EXECUTION.md](HPC_EXECUTION.md):
  enginy a cluster.
- [PLAYGROUND.md](PLAYGROUND.md): interaktivní sandbox.
