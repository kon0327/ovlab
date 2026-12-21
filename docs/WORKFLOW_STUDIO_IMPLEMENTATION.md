# Workflow Studio v současném OVLABu

Stav k 18. 12. 2026. [Vize](WORKFLOW_STUDIO.md) popisuje cílovou zkušenost.
[Tento plán](WORKFLOW_STUDIO_PLAN.md#8-phases) určuje rozsah první verze.
Výchozím bodem implementace je větev `feat/execution-backends` s revizí `eb7a14f`.

## Jak začít

Z kořene připraveného checkoutu spusťte `./ovlab editor --serve`. V prohlížeči
vyberte workflow a případně cíl. Tlačítko **Run** sestaví plán. Zkontrolujte
pořadí fází, počet epizod a vazby checkpointů. Teprve **Start run** založí
úlohu. Pro čistě lokální editaci bez serveru použijte `./ovlab editor`.

- [CPU příklad krok za krokem](../code/apps/workflow-builder/README.md#blocks-and-runs)
- [Cíle, úlohy a ovládání z CLI](../code/apps/benchctl/CLI_README.md#workflow-studio-and-detached-local-jobs)
- [Příklady cílů](../examples/targets/) pro Docker Compose a samostatné enginy

## Pořadí implementace a vazby na OVLAB

| Etapa | Co přibylo | Na co navazuje | Jak výsledek ověřit |
| --- | --- | --- | --- |
| 0 · Spuštění a sledování | `workflow_jobs.py`, `workflow_events.py`, `workflow_server.py` a panel Run | `ExperimentWorkflow`, kanonické výsledky, publikování reportů | Spustit CPU příklad, zavřít server, znovu se připojit a porovnat vědecký hash s CLI. Přerušit vlastní běh a zkontrolovat úklid. |
| 1 · Bloky a umístění | `blocks.js`, `workflow_targets.py`, `workflow_preflight.py` a `workflow_catalog.py` | Registr pluginů, `ConfigResolver`, `OvlabApplication.preflight`, existující enginy a přidělování GPU | Přeložit `openvla-eval` v obou pohledech. Ověřit shodu konfigurace, chybnou úlohu, konflikt umístění a odmítnutí při nedostatku VRAM. |
| 2 · Adaptéry a srovnání | Výběr uloženého checkpointu, větvení, varianty přesnosti, průběh ztráty a Resume | `workflow_checkpoints`, `workflow_resume`, úložiště tréninků a společné reporty | Zkontrolovat `plugin-pipeline-smoke`, původ checkpointu i přesměrování vazeb v kopiích. Spustit dvě větve sekvenčně a otevřít srovnání. |

### Co má jednoho vlastníka

- **Experiment.** Bloky, strom a YAML upravují stejný `ovlab.experiment/v1`.
  Při složitější dědičnosti nebo závislostech zůstane aktivní strom. Souřadnice
  bloků patří do `<id>.studio.json`. Srovnání přidává samostatné větve s
  `execution.max_workers: 1`. Přesnosti se rozvinou do samostatných evaluací.
- **Umístění.** `ovlab.target/v1` vybírá lokální backend, role, profil a případně
  jednu GPU. Cíl ovlivňuje identitu spuštění. Vědecká konfigurace zůstává stejná.
  `port: auto` se přidělí při spuštění spravované služby. `require_free_gib`
  kontroluje okamžitou dostupnost paměti před startem a při přidělení GPU.
- **Kompatibilita.** Prohlížeč pomáhá s editací. Rozhoduje plánovač v Pythonu.
  U vazby na trénink se kontroluje šablona. U uloženého checkpointu se navíc
  ověřuje dokončený trénink a manifest. Při spuštění provede trenér běžnou
  vazbu nad ověřeným výstupem. Plánování nespouští model ani simulátor.
- **Průběh.** Samostatný proces vlastní úlohu i po zavření prohlížeče.
  Záznamy úloh zůstávají mimo strom výsledků připojený do kontejnerů.
  Server přenáší události a průběh přes SSE. Resume použije uložený graf,
  zkontroluje dokončené fáze a naváže podle možností příslušného trenéra.
- **Rozhraní pluginů.** Katalog odvozuje volby z existujícího popisu nasazení
  a vazeb checkpointů. Volitelná sekce `studio` v kořeni manifestu je členěná
  podle jména poskytovatele politiky. Může zúžit `quantization`, `adapters`
  a uvést `gpu_counts` pro trénink. Piny externích projektů zůstaly beze změny.

Server poslouchá pouze na `127.0.0.1`. Kontroluje Host, Origin a token relace.
Prohlížeč smí vybírat cíle podle názvu z `configs/targets/` a konfigurace
z katalogu. Po změně plánu je nutné nové potvrzení. Odkazy na reporty jsou
podepsané pro danou relaci. URL se soukromým tokenem nesdílejte.

## Ověření a další postup

V izolovaném checkoutu prošel skutečný CPU běh přes Compose, odpojení serveru,
přerušení během spuštěné evaluace, úklid kontejnerů, Resume i otevření reportu.
Dvě kopie stejné CPU politiky dokončily po třech epizodách se stejným vědeckým
hashem jako přímý běh CLI. V pracovním checkoutu prošlo také plánování
evaluace po výběru uloženého adaptéru QuIC v prohlížeči.
Samostatně prošlo `--detach` přes enginy s automatickou
volbou TCP portu. `ovlab run --verify` potvrdil integritu uložených výsledků.

### Regrese první fáze

V Chromiu jsem z výchozího QuIC přepnul blok na OpenVLA LoRA, změnil počet
opakování a vrátil ho na původní hodnotu. Exportovaný YAML dal s cílem
`workstation` stejný plán jako příkaz
`./ovlab run openvla-eval --target workstation --plan --json`.
Jediným rozdílem byla cesta `spec`. Vědecký hash zůstal
`cf307d33ea82ba5873c96e80307e18fe0d1a06093aae2f8fb5a73e3bcd1d2302`.

OpenVLA-OFT s výchozím pozorováním LIBERO zobrazil chybu přímo na spoji.
Požadavek na 32 GiB při 22,352 GiB volné paměti odmítl server při startu.
Po odmítnutí je třeba plán znovu zkontrolovat. Automatické testy v
[`test_builder.py`](../code/tests/workflow_builder/test_builder.py) používají
pro tento případ náhradu `nvidia-smi` s pevnou hodnotou 16 GiB a kontrolují,
že nevznikla úloha ani adresář běhu.

S požadavkem 18 GiB se z prohlížeče spustila jedna epizoda LIBERO na GPU 0.
OVLAB přidělil TCP port, uložil oba kroky a vytvořil report. Vědecký hash
uloženého běhu odpovídal plánu a `ovlab run --verify` potvrdil integritu.
Robot během dvou kroků úkol nesplnil. Tento příklad ověřuje průchod celým
systémem. Pro měření úspěšnosti je třeba delší protokol.

Původní lokální Docker image očekávala registr na staré cestě
`/opt/ovlab/configs/plugins/registry.json`. Pro ověření jsem nad lokálními
obrazy se shodnými otisky závislostí sestavil testovací obrazy s aktuálním
kódem a registrem pod značkou `:studio-p1-test`. Značky `:local` zůstaly
beze změny.

### Opakování kontrol

```bash
bash deploy/scripts/test.sh
bash deploy/scripts/test.sh code/tests/workflow_builder/ \
  code/tests/unit/cli/test_workflow_studio.py \
  code/tests/unit/cli/test_workflow_checkpoints.py \
  code/tests/unit/cli/test_workflow_resume.py
node --test code/apps/workflow-builder/core.test.cjs
python deploy/scripts/build-workflow-catalog.py --check
```

1. Na fyzické GPU zbývá ověřit čekání na zařízení, reálný trénink
   s adaptérem a úklid GPU procesů po přerušení.
2. Dne 21. 12. 2026 prošla kontrola shodné relace Studia z Windows přes
   `curl.exe` i z WSL. V Chromiu prošlo obnovení relace a plánování bez
   spuštění úlohy. Ověřit ještě sledování živé úlohy a report přímo ve Windows.
3. Další etapa může propojit existující `--gpu-pool` a `--rollout-workers`
   s oddělenými ovládacími prvky Studia. CLI už podporuje také
   `ovlab slurm submit`. Cíle Slurm, více GPU v jednom cíli a vynucený
   limit VRAM zůstávají mimo první verzi.
