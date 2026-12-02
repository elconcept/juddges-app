# E5 CPU mapper — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dodać bezpłatne przetwarzanie E5/ONNX do istniejącego korpusu: własny census i hash konfiguracji, do 20 publicznych jobów, domyślnie jeden proces inferencji z czterema logicznymi CPU, oraz wznawianie z GitHub Releases.

**Architecture:** Zachować konfiguracje i płatny mapper Vertex. Dodać mały adapter E5 oraz osobną pętlę `cpu_mapping.py`, korzystającą z obecnych schematów Parquet, walidatorów, katalogów i `GitHubStore`. Jeden generator okien zależny od profilu będzie używany przez Prepare, Map i Load; jeden lekki koordynator na runnerze będzie jedynym autorem jego zapisów Release.

**Tech Stack:** Python 3.12; ONNX Runtime 1.23.2; tokenizers 0.22.1; NumPy 2.3.5 w encoderze; istniejący PyArrow 26.0.1 dla produkcyjnych plików korpusu; standardowe publiczne runnery `ubuntu-24.04`; istniejące `gh`/HTTP i immutable Releases.

**Spec:** Zlecenie root z 2026-12-01; `deploy/specs/USER_REQUIREMENTS.md`; kontrakt kandydata w `scripts/corpus/cpu-benchmark/cpu-model-manifest.json`. Przegląd kodu na HEAD `129498cd14f6ef67270842b2147904ee0f340e49`.

**Status:** Tasks 1–4 są zaimplementowane i przeszły 60 testów corpus oraz niezależne przeglądy encodera i mappera. Root dodał dispatcher loadera i test Prepare→Map→binary COPY; prawdziwy PostgreSQL CPU roundtrip czeka na hosted CI. Mały lokalny test na rzeczywistych wagach potwierdził bitową zgodność nowego adaptera z benchmarkiem na tym samym CPU (8 dokumentów, 3 zapytania). Hosted pomiary VNNI i AVX2-only są zapisane; pełny census CPU, remote query i UI/RAG nie są jeszcze zaliczone.

**Publikacja i hosted pilot:** Root potwierdził, że bezpieczny publiczny snapshot `b6eb297ef1c869c3e0a1819a5c195033720d614f` ma drzewo identyczne z lokalnym `129498cd14f6ef67270842b2147904ee0f340e49`. Nowe zmiany publikuje root jako kolejny bezpieczny snapshot; nie wolno przenosić starej prywatnej historii. Hosted pilot `juddges-compute`, run `46575739155`, zakończył się: 1,9266 chunk/s na 2 CPU, 3,6250 na 4 CPU i 3,4346 dla dwóch procesów po 2 CPU (whole wall). Na rzeczywistym EPYC 7763/AVX2 graf VNNI miał średnie cosine dokumentów 0,8913 wobec FP32 i został odrzucony. Run `46581641661` odtworzył i zmierzył kandydata U8U8 na Xeonie z VNNI. Run `46583116356` zmierzył go również na rzeczywistym przydziale AVX2-only. Są to dowody numeryczne; realne UI/RAG i produkcyjne zamrożenie pozostają oddzielnymi krokami.

## Global Constraints

- Bez obciążania NAS: census, embeddingi, import do bazy budującej snapshot i budowa indeksów odbywają się poza NAS.
- Standardowy publiczny GitHub Actions, najwyżej 20 jobów jednocześnie; bez większych płatnych runnerów i bez Google ADC/WIF w ścieżce CPU.
- Domyślnie jeden proces na czterech dozwolonych CPU (`intra_op_num_threads=4`, inter 1, batch 1), zgodnie z rzeczywistym hosted pomiarem. Pula nadal obsługuje eksperymentalne 2×2; query używa jednego procesu 2 CPU. Koordynator nie ładuje własnego modelu.
- Encodery pozostają załadowane przez wszystkie jednostki danego bucketu. Batch jest zawsze 1, ponieważ dynamiczne INT8 zależy od składu partii; nie łączyć tekstów w większy batch przy większym obciążeniu.
- Zachować byte-for-byte kanoniczne konfiguracje Vertex, obecny transport, płatne rezerwacje i ograniczenia wydatków.
- CPU ma osobny `config_hash`, tagi Prepare/Map/census/katalogów oraz osobny profil bazy. Nie używać census Vertex jako census E5.
- Zachować `DOC_SCHEMA`, `CHUNK_SCHEMA`, format katalogu 1, deskryptory `{tag,name,sha256,bytes}` i wektory little-endian FP16 długości 1536 bajtów.
- Dokumenty o dokładnie pustym tekście pozostają dokumentami z zerem chunków; pozostałe aktualne reguły walidacji tekstu i metadanych obowiązują nadal.
- Brak cichego truncation, zmiany modelu/kwantyzacji lub fallbacku do Vertex. Query API musi później używać tego samego E5 poza NAS; nie jest częścią tego mappera.
- Publikacja wyłącznie przez root z bezpiecznego snapshotu. Raporty publiczne zawierają dane corpus/model/hosted runner, bez prywatnych raportów kont, live inventory NAS ani historycznych credential metadata.

## Review Focus

- Granice tokenów zależą od prefiksu i specials; pojedynczy znak Unicode nie może zostać przecięty, a źródłowy tekst nie może mieć luk. Test w zadaniu 1.
- Loader obecnie sam rekonstruuje stare okna i odrzuci E5 bez zmiany tego jednego punktu. Test Prepare→Map→Load w zadaniu 5.
- Dwa procesy mogą oddawać wyniki w innej kolejności; UUID, offsety i wektory muszą zostać skojarzone z właściwymi wierszami. Test w zadaniu 2/3.
- Przerwany upload i gotowy checkpoint wymagają odtworzenia dokładnych bajtów; brak nieopłaconego checkpointu CPU może być przeliczony. Test w zadaniu 3.
- CPU nie może przypadkiem wejść w `TARIFF`, `gate`, `bind_project`, ADC ani finansowe warunki Vertex. Test rozdzielenia ścieżek w zadaniu 4.

---

## 1. Miejsca, które rzeczywiście wymagają zmiany

Ścieżki w tej tabeli są względne do `the repository root`.

| Plik / obecny punkt | Minimalna zmiana |
|---|---|
| `core.py:configuration()` | Przyjąć trzeci jawny model `intfloat/multilingual-e5-base`, z polem `profile=e5-base-768-onnx-int8-v1`. Dla dwóch modeli Vertex zwracać dokładnie obecne słowniki. |
| `core.py:windows()` | Pozostawić obecną funkcję. Dodać `profile_windows(text, cfg)`, delegujący dla Vertex do starej funkcji, dla E5 do tokenizera. |
| `prepare.py:count()` | Używać `profile_windows`; reszta liczników, selekcja raw i granice jednostek pozostają według obecnego kontraktu. |
| `mapping.py:input_rows()` | Używać tego samego `profile_windows`. Zachować `uuid5(document_id, chunker:index:start:end)`. Nie przerabiać płatnego `map_unit()`. |
| Nowy `profiles/e5-base-768-onnx-int8-v1.json` | Mały kanoniczny kontrakt produkcyjnego encodera, bez komentarzy operacyjnych zmieniających hash. |
| Nowy `cpu_e5.py` | Zweryfikowane artefakty modelu/tokenizera, token-safe okna, pojedynczy encoder i trwała pula 1×4 lub 2×2 CPU. Import ORT wyłącznie w procesach inferencji. |
| Nowy `cpu_mapping.py` | CPU Map na istniejącym schemacie; kompletny i częściowy checkpoint, odtworzenie uploadu, złożenie jednostki i uszczelnienie Release. Bez finansowych claimów. |
| `cli.py:census()` | Rozgałęzienie przed `TARIFF[cfg['model']]`; CPU raportuje koszt zewnętrznego API embeddingów `0`, bez wyliczania ceny Vertex. |
| `cli.py:plan()/run()/parser` | Osobny wybór CPU przed `gate`/`bind_limits`/`bind_project`; nowy `map-cpu-worker`; jawny model w choices. Zachować obecne komendy Prepare/reducer/catalog. |
| `release.py` | Zasadniczo bez zmian. Użyć obecnego native SHA, draft-first, deadline, retry, `require_clean`, `verify_receipt` i `seal`. |
| `load.py:expected_rows()` | Jedna podmiana generatora na `profile_windows`; `_documents()` korzysta już z `prepare.count()`. Nie osłabiać żadnego sprawdzenia źródła, profilu ani FP16. |
| Nowe `requirements-cpu.txt`, `requirements-cpu-load.txt` | Pierwszy: istniejące wymagania mappera + przypięty encoder. Drugi: istniejące wymagania loadera + sam `tokenizers==0.22.1`; bez ORT i wag na loaderze. |
| Nowy `.github/workflows/cpu-corpus-release.yml` | Dedykowany publiczny workflow CPU; census, pilot, wave, catalog, repair-upload; brak kroków Google auth i sekretów NAS. |
| `tests/test_cpu_profile.py`, `tests/test_cpu_mapping.py` i istniejące testy deployment | Kilka testów realnych granic i wznowień opisanych niżej, bez nowego frameworka testowego. |

Istniejący `shard-vectorize-release.yml`, `vertex.py` i `budget.py` nie potrzebują zmiany. Sam import modułu `vertex` dla pomocniczego `retry_time` nie inicjuje ADC ani predykcji.

### Dwa istotne punkty zgodności

1. `load._config()` porównuje słownik z `configuration(cfg['model'])`. Dlatego `cfg['model']` dla CPU pozostaje prawdziwym identyfikatorem `intfloat/multilingual-e5-base`, a wersjonowany profil jest dodatkowym polem. Nie trzeba zmieniać walidacji loadera na bardziej liberalną.
2. `cli.require_pilot()` wymaga obecnie `ui_smoke_passed`, a `plan()` i `run()` dodatkowo wiążą płatną alokację. CPU dostaje własną walidację kompletnego pilota, przepustowości i zgodności zewnętrznego query encodera. Pełny Map zachowuje pierwotny warunek rzeczywistego end-to-end smoke UI/RAG; census i trzy jednostki pilota można przygotować wcześniej. Nie fałszujemy danych finansowych ani wyniku UI i nie ustawiamy fikcyjnego projektu GCP.

## 2. Kontrakt profilu CPU

Tabela obejmuje nowego kandydata U8U8. Hosted run `46581641661` odtworzył identyczny SHA i zmierzył 11,385 chunk/s na Intel Xeon 6975P-C z VNNI; zgodność dokumentów z FP32 wyniosła średnio 0,978447. Run `46583116356` zmierzył 2,709 chunk/s na przydziale EPYC 9V74 bez VNNI, ze średnim cosine 0,975271 i minimum 0,961005 wobec FP32. Te same dokumenty U8U8 różnią się między kernelami CPU (średnie cross-CPU cosine 0,972647), mimo niemal jednakowego FP32. Nie gwarantować bitowej przenośności ani czasu z najszybszego runnera. Pozostają prywatny query pilot i rzeczywiste UI/RAG; pełny Map nadal nie jest dopuszczony.

Konfiguracja wynikowa musi obejmować wszystkie wartości wpływające na przestrzeń lub granice chunków:

| Pole | Wartość |
|---|---|
| `provider` / `model` / `profile` | `onnxruntime` / `intfloat/multilingual-e5-base` / `e5-base-768-onnx-int8-v1` |
| Model revision | `d128750597153bb5987e10b1c3493a34e5a4502a` |
| Model file | `onnx/model_quint8_u8u8.onnx` |
| Model SHA256 | `31a95354bba92327ea360043820082efaf9eac1402fc755e49fa3d36701690aa` |
| Źródło / kwantyzacja | FP32 SHA `84a4d426f7e87a6bf5bf195f0bae2c4a7d15f675b23ca96f42fab8326d7a77aa`; dynamic U8U8, per-channel, pełny zakres; wersje i parametry w kanonicznym profilu |
| Dostawa grafu | SHA-verified publiczny eksperymentalny Release; tokenizer nadal z przypiętego commitu HF |
| Tokenizer SHA256 | `62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626` |
| Runtime wersje | ORT `1.23.2`, tokenizers `0.22.1`, encoder NumPy `2.3.5` |
| Prefix | Dokładnie `passage: ` oraz `query: `, wraz z końcową spacją |
| Pooling / normalization | Attention-mask mean w float64 → L2 w float64 → float32, jak w pilocie → little-endian FP16 do korpusu |
| Wymiary / batch | Natywne 768 / jeden tekst na pojedynczą inferencję dokumentu lub query |
| Tokeny | Najwyżej 512 razem z prefiksem i specials; token count zapisany przy chunku obejmuje je również |
| Chunker | `utf8-e5-token-bounded-v1`, sufit 1800 bajtów, overlap do 160 oryginalnych bajtów, bez truncation |
| Jednostki | 1000 dokumentów / 64 MiB input+metadata / 20 000 chunków, jak obecnie |
| Checkpoint CPU | **4096 chunków**; odmienne od Vertex 1024, więc to część nowego hasha |

Zachować źródłowe rewizje, audyt UUID/union, `source_manifest_sha256`, `id_audit_sha256`, codec i regułę pustego tekstu z obecnego `core`. Hash nie obejmuje nazwy runnera, czasu, run ID ani affinity: te dane trafiają do osobnych receipts. Profile są rozdzielone nawet przy równych wymiarach.

Przejście float64→float32→FP16 jest jawne: bez tego dwie implementacje mogą inaczej zaokrąglać wartości przy granicy FP16. Nie nazywać kwantyzacji wag INT8 kodekiem wektorów — wynik korpusu nadal ma 1536 bajtów na chunk.

Zamrozić produkcyjny manifest dopiero po porównaniu INT8/FP32 na rzeczywistym hosted CPU. Nie zakładać, że graf VNNI daje jednakową jakość na nieprzebadanym CPU bez VNNI; zapisywać rodzinę CPU/flag w receipts i używać polityki dopuszczonych CPU wynikającej z tego pilota. Nie potrzeba pobierania FP32 w każdym produkcyjnym jobie.

## 3. Małe zadania implementacyjne

### Zadanie 1: Profil i jeden generator chunków

**Files:** nowy JSON profilu, `cpu_e5.py`, `core.py`, `prepare.py`, `mapping.py`; test `scripts/corpus/tests/test_cpu_profile.py`.

**Interfaces:**

- `configuration(model: str) -> dict` zachowuje sygnaturę.
- `profile_windows(text: str, cfg: dict) -> Iterator[tuple[int,int,str]]` w `core.py`.
- `load_tokenizer(cfg: dict, model_dir: Path | None = None)` w `cpu_e5.py`: zweryfikowany tokenizer, cache per proces/profil; nigdy ORT.
- `download_assets(cfg: dict, model_dir: Path, *, tokenizer_only: bool) -> dict`: pobranie z przypiętej rewizji, temp+rename, oczekiwane SHA. Nie pobiera shardu benchmarkowego ani FP32.

- [x] Dodać test, że hashe Vertex pozostają `77517eafbcb3711f75ac17235fe4d76e7d8180e468845834f7e95b9ec54cbe51` i `4430d16aca117334bd980d02bfca08f8cbf59a03eb8af73f415ab23154280f06`, a CPU ma inny hash. Zmiana SHA modelu/tokenizera, prefiksu, batcha lub chunkera zmienia CPU hash.
- [x] Dodać jeden test granic z Unicode, ponadlimitowym wejściem, pustym tekstem i niedozwolonym NUL/whitespace-only. Wymagać identycznych oryginalnych wycinków UTF-8, pełnego pokrycia tekstu i token count ≤512 po dodaniu prefiksu/specials.
- [x] Przenieść sprawdzony algorytm benchmarku do `cpu_e5.py`, zachowując końcową ponowną kontrolę tokenów po binary search. Tokenizer ma `no_truncation()` i `no_padding()`. Walidację wejścia ze starego `windows()` zachować również dla CPU.
- [x] Zamienić dwa wywołania w `prepare.count()` i `mapping.input_rows()` na dispatcher. Oryginalny `windows()` pozostawić dostępny i niezmieniony.
- [x] Uruchomić `python -m unittest scripts.corpus.tests.test_cpu_profile scripts.corpus.tests.test_pipeline`; oczekiwane: nowe testy i istniejący Vertex przechodzą bez inferencji i API.

Nie inicjować tokenizera podczas samego `config`/`tags`/walidowania katalogu. Ścieżka artefaktów jest operacyjna (`CORPUS_CPU_MODEL_DIR`), a tożsamość weryfikowana SHA z profilu. Sprawdzać SHA przy ładowaniu raz na proces, a nie dla każdego fragmentu.

### Zadanie 2: Encoder i trwała pula 1×4 / 2×2 CPU

**Files:** `cpu_e5.py`, `requirements-cpu.txt`, test `test_cpu_profile.py`.

**Interfaces:**

- `CpuPool(cfg: dict, model_dir: Path, cpu_sets: tuple[tuple[int,...], ...])`, context manager.
- `CpuPool.encode_passages(texts: Sequence[str], *, admit_until: float | None) -> Iterator[tuple[bytes,int]]`: wyniki w kolejności wejścia; przy terminie zwraca tylko ukończony ciągły prefiks.
- Prywatny encoder pojedynczego procesu zwraca `(fp16le_bytes, token_count)` i nigdy nie wywołuje sieci.

- [x] Dodać test z kontrolowanym wynikiem sesji ONNX: właściwe ID paddingu 1, maska, mean/L2, 768 skończonych komponentów, 1536 bajtów FP16 i norma w tolerancji loadera 0,002. Nie pozwolić na truncation ani wynik o złym wymiarze.
- [x] Obsłużyć jeden proces 4 CPU przez `spawn` (domyślny hosted mapper) oraz dwa procesy przez `spawn`, z osobnymi zestawami `allowed[:2]` i `allowed[2:4]`; odmówić startu przy mniej niż czterech dozwolonych CPU. Dwa executory po jednym workerze upraszczają jawne przypisanie affinity.
- [x] Ustawić affinity i env przed importem ORT/NumPy w dziecku: `TOKENIZERS_PARALLELISM=false`, BLAS/MKL 1; ORT intra zgodne z affinity (2 lub 4)/inter 1, sequential, spinning off, wyłącznie CPUExecutionProvider. Sesje żyją przez cały job.
- [x] Koordynator utrzymuje najwyżej jedno zadanie na proces (jedno w 1×4, dwa w 2×2), każde batch 1; nie używać eager `executor.map()` dla całej fali ani async gather ośmiu sesji. Zachowywać numer wejścia i uporządkować wyniki przed zapisem.
- [x] Dodać test opóźnionego pierwszego wyniku i drugiego szybszego: brak zamiany wektorów, dwa rozłączne affinity, brak trzeciego encodera. Rzeczywiste affinity/zużycie pamięci potwierdzić jednym małym hosted smoke, nie pełnym korpusem.

Wymagania encodera instalować osobno od backendu/loadera. Produkcyjny mapper używa przypiętego PyArrow z `requirements.txt`; inna wersja PyArrow w wcześniejszym benchmarku nie uprawnia do nadpisywania już opublikowanych plików.

### Zadanie 3: CPU Map z dotychczasowym formatem i wznowieniami

**Files:** nowy `cpu_mapping.py`; test `scripts/corpus/tests/test_cpu_mapping.py`.

**Interfaces:**

- `map_cpu_unit(store, cfg, unit, out: Path, pool: CpuPool, *, handoff: Path, admit_until: float | None) -> dict`.
- Użyć z `mapping.py`: `CHUNK_SCHEMA`, `input_rows`, `checkpoint_groups`, `checkpoint_identity`, `validate_checkpoint`, `validate_unit`, `throughput`.
- Własny mały envelope CPU `pending.json`: `version`, `execution="cpu-local"`, `input_unit_hash`, `config_hash`, `payload`. Żadnego sztucznego `claim` ani debetu znaków.

- [x] Sprawdzać hash jednostki, sealed Prepare i checksum dokumentów; przeliczyć `COUNTERS` przez wspólny chunker, jak obecny mapper.
- [x] W przypadku gotowego manifestu zweryfikować payload i zwrócić istniejący wynik bez ładowania modelu. Istniejące checkpointy pomijać po ich deskryptorach; wszystkie bajty i wiersze sprawdzić przy finalnym składaniu.
- [x] Wygenerować najwyżej 4096 wierszy checkpointu, zapisując tokeny oraz bytes FP16. Zachować `identity` i `calibration`; dla CPU `requests` to liczba lokalnych inferencji, `retries=0`, `seconds` to czas ścienny grupy dwóch procesów. Opisać lokalne znaczenie w receipt.
- [x] Utrwalić plik i CPU envelope atomowo/fsync **przed** `store.put()`. Po sukcesie usunąć pending. Wznowienie weryfikuje deskryptor, config, unit, nazwę/zakres i wiersze; nie potrzebuje Vertex reservation.
- [x] Przy końcu budżetu przerwać przyjmowanie nowych tekstów, odebrać najwyżej dwa zadania w locie i zapisać ukończony ciągły prefiks jako `part-start-end.parquet`. Istniejący `checkpoint_groups()` obsługuje te zakresy; nie tworzyć później nakładającego się całego checkpointu.
- [x] Złożyć końcowy Parquet w kolejności źródłowej, policzyć tokeny, zapisać manifest o obecnym kształcie, następnie `seal`. Jednostki bez tekstu mają pusty chunks Parquet, zero inferencji i poprawny manifest.
- [x] Dodać jeden test przerwania uploadu i wznowienia w nowym procesie: dokładny SHA checkpointu pozostaje ten sam, drugi encoder nie jest wywołany dla już policzonych wierszy. Drugi test obejmuje soft deadline, out-of-order wyniki, złożenie prefiksu i odrzucenie obcego config/payload.

Brak zapisanego, nieopłaconego checkpointu CPU po twardej awarii pozwala przeliczyć brakujący zakres. Nie wprowadzamy kosztowych generacji/claims z Vertex. Nie nadpisujemy istniejących assetów, ponieważ kalibracja/czas mogą sprawić, że ponowne liczenie da inne bajty nawet przy tych samych wektorach.

### Zadanie 4: CLI i publiczny workflow produkcyjny

**Files:** `cli.py`, nowy `.github/workflows/cpu-corpus-release.yml`, test `test_cpu_mapping.py`, krótki opis `scripts/corpus/README.md`.

**Interfaces:**

- `cpu_plan(store, cfg, args, out) -> list[dict]`: zweryfikowany scope pilota/fali z pełnego census CPU.
- `cpu_worker_units(units: list[dict], worker_index: int, workers: int = 20) -> list[dict]`: deterministyczne `units[worker_index::workers]`; nigdy nie partycjonować dopiero po odfiltrowaniu gotowych jednostek.
- Nowa komenda `map-cpu-worker --scope pilot|full --wave N --worker-index N --workers N --receipts DIR --handoff-dir DIR`, używająca jednej puli dla wszystkich swoich jednostek.

- [x] Dodać CPU branch w census i w planowaniu **przed** cenami, `require_pilot`, `gate`, `bind_limits` i `bind_project`. Utrzymać dotychczasowe wyniki/wywołania dla Vertex. CPU koszt `0` dotyczy zewnętrznego API embeddingów, nie obietnicy ceny każdej możliwej platformy obliczeniowej.
- [x] Dla pełnego CPU scope wymagać pełnego własnego census (60 źródeł, ta sama zweryfikowana unia 2 691 850 dokumentów) oraz kompletnego CPU pilota trzech jednostek z `pilot_units()`. Te jednostki są prawdziwym wynikiem korpusu i są ponownie użyte w pełnej fali. Bez wymagań finansowych/ADC GCP. Pełny scope dodatkowo wymaga prawdziwego receipt UI/RAG i zgodnego query-profile; jego braku nie wolno oznaczać jako sukces. Census i zakres pilot są dostępne przed tym etapem.
- [x] Nowy workflow ma `if: github.event.repository.private == false`, `ubuntu-24.04`, `contents: write` tylko tam, gdzie publikuje, oraz istniejącą globalną grupę `juddges-corpus-production`, `cancel-in-progress: false`.
- [x] Census: istniejąca macierz 60 źródeł z `max-parallel:20`, pobiera tylko tokenizer i dane źródłowe. Następny job składa i uszczelnia census. Powtórzenie omija poprawne opublikowane źródła.
- [x] Pilot: jeden runner, dwa procesy, trzy jednostki. Fala: **20 jobów worker-index 0…19**, każdy obsługuje swój stały podzbiór maksymalnie 200 jednostek bieżącej fali. Dzięki temu jest 20 pobrań modelu na falę, a nie 200 inicjalizacji jobów/modeli.
- [x] Ustawić `timeout-minutes:355`; od pierwszego kroku `CORPUS_MAP_DEADLINE=start+345 min`; CPU admission kończy się dwie minuty wcześniej. Pozostałe dziesięć minut służy receipts/handoff. `GitHubStore` już czyta ten deadline; bez env domyślnie miałby tylko 40 minut.
- [x] Po każdej jednostce zapisać receipt. Gdy worker kończy budżet, wystawić status partial również dla jego nieuruchomionych jeszcze jednostek, aby istniejący `finish-wave` nie otrzymał pozornie kompletnego zbioru. Nie pobierać modelu, jeśli wszystkie jednostki są już sealed.
- [x] Upload handoff tylko gdy istnieje CPU pending; artefakty z nazwą run attempt i worker, mała retencja. Recovery ma weryfikować repo/workflow/commit i dokładny hash/config jednostki, analogicznie do istniejącego wzorca, lecz bez paid ledger. Ukończone dane trwałe pozostają w Releases.
- [x] Reducer używa istniejącego `finish-wave` i `verify_receipt`; przy partial nie publikuje kompletnego katalogu. `catalog` dopiero po wszystkich falach. `repair-upload` nadal usuwa wyłącznie dokładnie wskazany pusty `starter`; dla CPU nie ma ścieżki rekonsyliacji kosztowych claimów.
- [x] Test: przy pustych env GCP/budget wywołania CPU nigdy nie dotykają atrap `gate`, `bind_project` ani `adc` ustawionych na wyjątek. Test partycjonowania wymaga pełnego pokrycia fali bez duplikatów. Krótki test YAML sprawdza public-only, 20, brak auth Google oraz właściwe terminy.

W istniejącej ścieżce `--local-store` zablokowany jest płatny Map. Warunek uzależnić od provider: CPU LocalStore jest przydatny do małej integracji offline, Vertex nadal wymaga GitHuba. Workflow produkcyjny CPU zawsze używa `GitHubStore`.

### Zadanie 5: Zgodność loadera i małe uruchomienie przekrojowe

**Files:** `load.py`, nowy `requirements-cpu-load.txt`, istniejący `tests/deployment/test_corpus_loader.py`, dokumentacja CPU.

- [ ] Zamienić generator w `CorpusLoader.expected_rows()` na `profile_windows(doc['full_text'], self.cfg)`. Zachować sprawdzenie UUID, indeksu, bajtów, tekstu, normy FP16, liczników i singleton profilu bazy.
- [ ] Dodać jeden parametr CPU do testu Prepare→Map→binary COPY z tekstem wymagającym skrócenia okna i dokumentem pustym. Użyć małej deterministycznej atrapy encodera, rzeczywistego przypiętego tokenizera lub kontrolowanego testowego tokenizera; żadnej zewnętrznej inferencji.
- [ ] Loader CPU dostaje tylko plik tokenizera zweryfikowany SHA i przypiętą bibliotekę tokenizers, bez grafu ONNX. W normalnej ścieżce docelowej loader wykonuje tę walidację na builderze poza NAS przed snapshotem.
- [ ] Uruchomić obecne testy corpus bez zmian w ich Vertex assertions, nowe testy CPU i jeden istniejący PostgreSQL roundtrip z CPU profilem. Nie dodawać pełnego korpusu do CI kontraktów.
- [ ] Po pomyślnym hosted benchmarku wykonać jeden mały realny test adaptera (kilka fragmentów z prefiksami i jeden restart z checkpointu), a następnie produkcyjny census i pilot trzech jednostek. Nie powtarzać benchmarku na całym zbiorze.

## 4. Dlaczego checkpoint 4096 i pojedynczy autor Release

GitHub dokumentuje dla publicznego `ubuntu-24.04` 4 vCPU, 16 GB RAM i bezpłatne standardowe runnery [1]. Limit Free to 20 równoległych jobów, a pojedynczy hosted job ma limit 6 godzin [2]. To limit współbieżności, nie gwarancja uruchomienia dwudziestu jobów natychmiast.

`GITHUB_TOKEN` ma 1000 REST requests/h/repo, a ogólne limity wtórne obejmują około 500 zapisów treści/h oraz 80/min; GitHub może stosować niższe progi dla konkretnych operacji [3]. Dwa procesy obliczeniowe nie powinny oznaczać czterdziestu niezależnych autorów Release. Przy szerokości 4096 i dwóch procesach inferencji koordynator publikuje znacznie rzadziej niż co 1024 teksty; odpadają też wszystkie kosztowe claimy.

Zachować istniejące retry/backoff i porównanie natywnych SHA. Nie obiecywać pełnej przepustowości równej 20×wynik pilota, bo trzeba uwzględnić pobieranie, publikację i oczekiwanie na limity. Census nadal może wymagać wznowienia po limitach publikowania; opublikowane źródła pozostają gotowe. Nie projektować teraz własnej rozproszonej kolejki ani współdzielonego serwera tokenów.

## 5. Ścieżka wykonania po implementacji

Komendy są zaimplementowane. Uruchomienie produkcyjne nadal wymaga rzeczywistych dowodów opisanych w planie i niezmiennych Releases.

```bash
# Identyfikacja konfiguracji bez modelu, sieci ani płatnego API:
python -m scripts.corpus.cli --model intfloat/multilingual-e5-base config

# Fazy nowego workflow CPU: census -> pilot -> wave 0..N -> catalog.
# Pojedynczy worker produkcyjny (workflow dostarcza token GitHuba i deadline):
python -m scripts.corpus.cli --model intfloat/multilingual-e5-base \
  map-cpu-worker --scope full --wave 0 --worker-index 0 --workers 20 \
  --receipts receipts --handoff-dir corpus-handoff
```

Kolejność gotowości: hosted pomiar encodera → zamrożony profil/mały test adaptera → pełny census E5 → trzy jednostki prawdziwego pilota → fale z checkpointami → pełny sealed catalog. Nie jest potrzebny projekt GCP ani budget evidence do darmowych obliczeń. Przed pełnymi falami pozostaje wymagany rzeczywisty end-to-end smoke UI/RAG oraz zgodny zewnętrzny query encoder. Gotowy katalog służy później do zbudowania snapshotu poza NAS.

Sam ten plan nie włącza obsługi E5 w backendzie: obecny backend i Compose pozostają Vertex. To celowa granica zadania; przed użyciem korpusu przez aplikację potrzebny jest zdalny query encoder E5 oraz kontrola identycznego profilu/hash. Obecna blokada profilu w loaderze musi nadal uniemożliwiać dopisanie E5 do istniejącej bazy Vertex.

## Źródła i dowody

- Kod lokalny: `scripts/corpus/{core,prepare,mapping,cli,release,load,vertex}.py`, `scripts/corpus/tests`, `tests/deployment/test_corpus_loader.py`, `shard-vectorize-release.yml`; HEAD i dwa istniejące hashe konfiguracji sprawdzone odczytem w tym zadaniu.
- Kontrakt E5: istniejący manifest i kod benchmarku; potwierdzony przez agenta CPU bez dodatkowych pomiarów. Hosted jakość/CPU zatwierdza root.
- [1] [GitHub-hosted runners reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), odczyt 2026-12-01.
- [2] [GitHub Actions limits](https://docs.github.com/en/actions/reference/limits), odczyt 2026-12-01.
- [3] [GitHub REST API rate limits](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api), odczyt 2026-12-01.

## Kontrola planu

Wszystkie pięć wymienionych ryzyk ma przypisany test. Nie zmieniamy SQL/indeksów, aplikacyjnego query providera, płatnej ścieżki Vertex ani istniejących formatów danych. Konieczna podmiana generatora w loaderze została ujęta jawnie. Plan nie wymaga pełnego ML w testach ani nowych usług.

## Ownership for parallel implementation

- Encoder/profile worker: `core.py`, `prepare.py`, the `input_rows` dispatcher in
  `mapping.py`, new `cpu_e5.py`, profile JSON, CPU requirements and profile tests.
- Mapper/CLI worker: new `cpu_mapping.py`, CPU command integration in `cli.py`,
  CPU workflow, mapping tests and CPU usage documentation. Do not edit the
  encoder/profile worker's files.
- Root: loader dispatch/requirements and end-to-end integration, query-service
  follow-up, review, commits and publication. Preserve the existing Vertex code
  path and its recorded profile hashes.

The hosted CPU pilot must finish before the profile is used for a real full
census; the implementation may be tested with deterministic fixtures meanwhile.
