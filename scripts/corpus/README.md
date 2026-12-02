# Przygotowanie polskiego korpusu i Map

Uruchamiaj z katalogu głównego repozytorium na Pythonie 3.12. `requirements.txt` obejmuje tylko runner przygotowania i Map. `python -m scripts.corpus.cli config` zwraca dokładny profil i SHA-256. `python -m scripts.corpus.cli tags` podaje nazwy trzech głównych Releases. Dla innego profilu przekaż `--model` **przed** nazwą podkomendy. Obecne domyślne wdrożenie aplikacji wyszukuje w przestrzeni `text-multilingual-embedding-002`.

```bash
python -m pip install -r scripts/corpus/requirements.txt
python -m unittest discover -s scripts/corpus/tests -p 'test_pipeline.py'
python -m unittest discover -s scripts/corpus/tests -p 'test_release_workflow.py'
python -m scripts.corpus.cli config
python -m scripts.corpus.cli tags
```

## Bezpłatny census

W ustawieniach repozytorium włącz **immutable releases** przed pierwszą publikacją. Przebieg GitHub Actions `Corpus census and Vertex Map`, faza `census`, uruchamia 60 preparerów z limitem 20 naraz. Zapis każdego release zaczyna się w trybie draft, po sprawdzeniu sum SHA-256 ostatni krok publikuje prerelease i weryfikuje `immutable: true` z API. W przypadku przekroczenia limitu GitHub ponów zakończone błędem joby po odnowieniu limitu. Draft zachowuje ukończone assety. Przy zerobajtowym wpisie `starter` zastosuj poniższą procedurę `repair-upload`. Porównanie rozmiaru i SHA-256 chroni przy wznowieniu. Runner potrzebuje `contents: write` w repozytorium. Faza census korzysta wyłącznie z publicznych danych i GitHuba.

Każde z 55 źródeł kanonicznych i pięciu źródeł raw pobierane jest po przypiętym commicie Hub. Preparer sprawdza pełny LFS SHA-256, rozmiar oraz liczbę wierszy. Jedno `iter_batches` przechodzi przez grupy źródłowe. W raw sprawdza pełne `_id` we wszystkich ośmiu pozycjach z audytu. ID, położenie, tekst i pola pozostałe w źródle trafiają do Parquet. Błąd wiersza zgłasza ścieżkę i pozycję. Pusty tekst, niezgodny identyfikator, konflikt sum lub przekroczenie ograniczeń zatrzymuje źródło przed publikacją jego manifestu. Plik ID z niezależnego audytu zapewnia kontrolę globalnej unikalności dla przypiętych rewizji.

Jednostka ma domyślnie najwyżej 1000 wyroków, 20 000 fragmentów oraz 64 MiB oszacowanych danych wejściowych (tekst z zakładkami i metadane). Granice plików pozostają osobne. Grupa wynikowa obejmuje najwyżej 32 dokumenty lub 256 fragmentów. Każdy zakodowany asset musi mieć mniej niż 1 500 000 000 bajtów. `census.json` zawiera wszystkie jednostki, liczbę fal, dokładne liczniki wejścia oraz dwie kalkulacje online. W kalkulacji górnej każdy znak Unicode z zakładkami liczy się jako płatny, łącznie z białymi znakami. Osobny licznik `nonspace_characters` pomija znaki Unicode uznane za odstęp. Doliczamy 20% na retry i niejednoznaczne żądania. Rachunek dostawcy wymaga potwierdzenia SKU.

Dla jednego źródła można wykonać przygotowanie bez GitHuba. Poniższa komenda pobiera wyłącznie ostatni plik NSA. Argument `--file /path/to/file` wykorzystuje istniejącą przypiętą kopię. `prepare-local --source-spec SPEC.json --file FILE` obsługuje małą próbkę z deskryptorem takim jak `sources()` i wymaga `--local-store`.

```bash
python -m scripts.corpus.cli --local-store /tmp/corpus-releases prepare --source nsa-00045
```

## Pilot, fale i kontrola kosztów

Ustaw Variables `GCP_PROJECT_ID`, `GCP_LOCATION`, `CORPUS_BUDGET_EVIDENCE`; w Secrets dodaj `GCP_WORKLOAD_IDENTITY_PROVIDER` i `GCP_SERVICE_ACCOUNT`. Dowód uprawnień kredytu i taryfy zapisuje administrator po sprawdzeniu w rozliczeniach Google właściwego projektu, regionu, SKU, terminu ważności i salda. `evidence_ref` wskazuje na ten zapis. Ustaw bezpieczny termin ważności samej weryfikacji w `expires_on`. Nie umieszczaj tokenów ani informacji płatniczych w polach przekazywanych do workflow. OIDC odnawia Google ADC w trakcie przebiegu.

Pola zmiennej JSON `CORPUS_BUDGET_EVIDENCE`:

| Pole | Weryfikowana wartość |
|---|---|
| `budget_verified`, `sku_verified` | JSON `true` dopiero po potwierdzeniu kredytu oraz SKU |
| `project`, `location`, `model`, `config_hash` | Dokładne środowisko i SHA z `config` |
| `eligible_credit_usd` | Aktualne, potwierdzone saldo tego kredytu na wybrany SKU |
| `embedding_budget_usd` | Dodatni limit, najwyżej 270 USD. Oddzielnie pozostaje 30 USD rezerwy potwierdzonego kredytu |
| `online_usd_per_1000_characters` | Zweryfikowana cena za tysiąc znaków online, co najmniej stawka profilu |
| `rpm`, `tpm` | Rzeczywiste dostępne limity żądań i tokenów na minutę dla projektu, dodatnie całkowite |
| `settled_catalogs` (opcjonalnie) | Mapa nazw `pilot` / `wave-0000` itp. na SHA-256 bajtów ich opublikowanego `catalog.json`. Dołącz wyłącznie katalogi, których wszystkie opłaty (w tym retry i przerwane rezerwacje) uwzględnia sprawdzone bieżące saldo |
| `evidence_ref`, `expires_on` | Odnośnik do dowodu oraz data ISO, wyłączna, według UTC |

1. Uruchom fazę `pilot` po zakończeniu pełnego census. Sprawdza koszt trzech stałych reprezentatywnych jednostek, po jednej court, NSA i raw. Przetwarza je kolejno. Pierwsza poprawna bramka przypisuje alokację do jednego profilu, projektu i regionu. Publikuje `catalog.json` w tagu pilota. `token_count`, `elapsed_seconds` i `calibration` każdego markera umożliwiają wyliczenie wielkości kolejnej jednostki. `calibration` przechowuje rzeczywiste żądania, retry, tokeny/min, żądania/min oraz dokumenty i chunki/s podczas generowania zachowanych checkpointów. `elapsed_seconds` opisuje ostatnie wykonanie Map tej jednostki. Chunks i koszty pilota wliczają się do pełnego przebiegu.
2. Po załadowaniu pilota i sprawdzeniu UI zapisz w Variable `CORPUS_PILOT_EVIDENCE` obiekt JSON z `ui_smoke_passed: true`, `pilot_sha256` równym natywnemu SHA-256 **bajtów assetu** `catalog.json` pilota i `evidence_ref` wskazującym na raport testu, `target_minutes` (liczba całkowita 20–35) i `max_chunks_per_job` (dodatnia liczba całkowita). Wybierz ten limit na podstawie najwolniejszego pomiaru sekund/chunk spośród trzech jednostek. Bramka oblicza go z większego z `elapsed_seconds` i `calibration.prediction_seconds`, podzielonego przez `chunks`. Odrzuca rozmiar przekraczający zadany czas albo wymagający ponad 380 części największej jednostki. Zmiana liczby chunków na pojedyncze wykonanie zachowuje config hash, rezerwacje, checkpointy i rozmiar jednostki w katalogu.
3. Faza `wave` przyjmuje indeks od zera do `wave_count - 1`. Dla każdej fali ponownie sprawdza kwotę **całego korpusu** względem limitu dożywotniego. Pierwsza uprawniona sesja utrwala ten limit oraz stawkę. Osobno porównuje pozostałą ekspozycję z aktualnym saldem po rezerwie 30 USD. Po weryfikacji SHA-256 i kompletności odlicza wyłącznie unikalne jednostki z katalogów wskazanych jako rozliczone w aktualnym dowodzie. Każda pozostała jednostka (również z niejednoznaczną rezerwacją) zachowuje pełne 120% w kalkulacji salda. Nakładające się katalogi pilota i fali rozlicza jeden raz. Jeżeli pełny koszt przekracza potwierdzone środki, zachowaj opublikowane dane przygotowania i pilota. Jedno wykonanie przetwarza do `max_chunks_per_job` nowych chunków jednostki. Przy statusie `partial` reducer wypisuje `rerun_wave` i listę nieukończonych jednostek. Ponownie uruchom **tę samą falę**. Gotowe jednostki i zakresy checkpointów zachowują dotychczasowe sumy i pozycje; opublikowany katalog pojawia się po otrzymaniu kompletnych wyników całej fali. Kolejne fale uruchamiaj po zakończeniu poprzedniej. GitHub może zastąpić oczekujący run w grupie concurrency po zgłoszeniu następnego. Każda fala ma maks. 200 jednostek, `max-parallel` 20, a worker dostaje 1/20 łącznego RPM i TPM. Rzeczywista przepustowość zależy też od limitów publikacji GitHub.
4. Faza `catalog` wymaga kompletu zatwierdzonych fal. Publikuje pełny `catalog.json`. Loader pobiera ten katalog przez `gh release download "$TAG" --pattern catalog.json`. Każdy wpis podaje osobne deskryptory dokumentów i chunków. Faza pilota wystawia taki sam kontrakt tylko dla jego trzech jednostek.

Przed każdą grupą maksymalnie 1024 chunków mapper trwale rezerwuje wszystkie jej wejściowe znaki + 5% na retry. Numer rezerwacji ma unikalną nazwę, której nie można nadpisać. Po udanej grupie zapisuje Parquet checkpoint. Następna próba uznaje przerwaną rezerwację za w całości wykorzystaną. Nowa próba z brakującym opłaconym zakresem wymaga dokładnych bajtów checkpointu; sam wolny limit jednostki nie uruchamia powtórnej predykcji. API `predict` nie udostępnia odzyskiwalnego wyniku przy zerwaniu między odpowiedzią a checkpointem. Gotowe checkpointy i jednostki są ponownie używane. 429, 408, wybrane 5xx i błędy transportu dostają najwyżej trzy próby z jitterem i `Retry-After`. Przed wysłaniem kolejne próby pobierają środki z już zapisanej rezerwacji. Model `-002` ma najwyżej pięć tekstów w żądaniu, używa natywnych 768 wymiarów i blokady po 2027-04-01. `-001` ma jeden tekst i jawne `outputDimensionality=768`. Zadanie `RETRIEVAL_DOCUMENT`, wyłączenie `autoTruncate`, sprawdzenie `statistics.truncated`, wektor 768 skończonych liczb o niezerowej normie i normalizacja L2 obowiązują dla obu modeli. Model zapytań musi mieć ten sam profil i `RETRIEVAL_QUERY`.

Konfiguracja w wersji 2 stosuje `preserve-exact-empty-zero-chunks-v1`. Dokument z dokładnym ciągiem `""` zachowuje ID, puste `full_text` i oryginalne metadane w PostgreSQL i Meili. Wchodzi do liczników `documents` i `metadata_only_documents`; ma zero chunków, tokenów i embeddingów, a wektor dokumentu w PostgreSQL ma wartość NULL. Jednostka zawierająca wyłącznie takie dokumenty publikuje poprawny Parquet o zerowej liczbie wierszy. Wartości null, inne typy, tekst składający się z samych białych znaków i rzeczywisty znak NUL nadal zatrzymują przygotowanie. Nowy hash profilu wymaga oddzielnych manifestów Prepare, Map i katalogu.

## Odzyskiwanie opłaconego checkpointu

Przed wysłaniem ukończonej grupy do Release mapper utrwala plik Parquet i `pending.json` z jego SHA-256 oraz identyfikatorem rezerwacji. Wysyłka respektuje HTTP 403/429, `Retry-After` i czas resetu. Limit powtórzeń lub zbyt odległy reset kończy krok Map. Od początku joba biegnie wspólny limit 40 minut na przygotowanie środowiska, uwierzytelnienie, pobieranie danych i Map. Nowe żądania mogą wystartować do 38. minuty. Mapper sprawdza czas podczas oczekiwania na RPM/TPM, ADC i backoff oraz ponownie weryfikuje uprawnienie do wydatku bezpośrednio przed wysłaniem. Wysłane żądanie ma 70 s limitu całkowitego. Mapper odbiera wszystkie odpowiedzi w locie i zapisuje również ukończone żądania z grupy, której nie zdążył zamknąć. Przed twardym limitem 40 minut pozostaje do 50 s na zapis po najpóźniejszej dopuszczonej odpowiedzi. Job ma 50 minut, z około 10 minutami na przekazanie checkpointu. Krok `always()` próbuje zapisać pozostałe pliki jako artefakt Actions `paid-<próba>-<jednostka>` na 30 dni (w granicach ustawień retencji repozytorium).

1. Odczytaj ID runu i numer próby, w której zapisano artefakt.
2. Uruchom ten sam workflow z tej samej rewizji, tym samym modelem, fazą i falą. Podaj `recovery_run_id` oraz `recovery_attempt`. Każda jednostka pobiera wyłącznie pasujący artefakt z uwierzytelnionego, wcześniejszego wykonania tego workflow.
3. Mapper sprawdza sumę payloadu, rezerwację w Release, hash konfiguracji i manifestu jednostki, SHA dokumentów, schemat Arrow, kolejność i pełne pola chunków, tokeny i normę wektorów FP16. Następnie publikuje te same bajty z zachowaniem pierwotnego debetu. Jeśli grupa jest niepełna, artefakt zawiera `inflight.parquet`, pozycje ukończonych żądań, liczbę wysłanych prób i najwcześniejszy czas ponowienia. Worker weryfikuje zapis względem oryginalnej rezerwacji, po czym przed wznowieniem zapisuje w Release jednorazowy marker `continue-…` z SHA artefaktu i wskazaniem poprzedniej generacji. Dokończenie grupy zachowuje tę samą rezerwację. Wysłane żądanie z utraconą odpowiedzią można ponowić tylko z zachowanych środków na retry, w granicach trzech łącznych prób. Zamknięte pozycje nie są ponownie wysyłane. Reducer raportuje stan `partial` i `handoff_units` do czasu ukończenia jednostek. Dla `starter` najpierw użyj procedury poniżej.

Nagła utrata runnera przed zapisem aktualnego stanu (także po zużyciu jednorazowego markera), usunięcie lub wygaśnięcie artefaktu oraz jednoczesna niedostępność Releases i usługi artefaktów mogą uniemożliwić odzyskanie bajtów. Mapper zachowuje wcześniejszy debet i zatrzymuje brakujący zakres. Dla uruchomienia CLI zachowaj katalog `--handoff-dir` między próbami. [Limity API GitHuba](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api) · [Pobieranie artefaktów według runu](https://github.com/actions/download-artifact)

## Odzyskiwanie draftu

Sprawdzenie stanu, rozmiaru i identyfikatora `starter` odróżnia przerwany upload od kompletnego assetu. Wybierz fazę `repair-upload` tego samego workflow, ten sam model i podaj `repair_tag`, `repair_asset` i `repair_asset_id` z komunikatu błędu. Wspólna grupa współbieżności wykonuje naprawę oddzielnie od wysyłania. Faza ma wyłącznie dostęp do Releases. Po naprawie ponów fazę, która przesyłała plik. Tylko zerobajtowy, ciągle niedokończony wpis o tej samej nazwie i numerycznym ID w draft może zostać usunięty. Niezgodny stan, identyfikator lub suma już przesłanego assetu zatrzymuje proces do wyjaśnienia.

Dla `claim-NNNN.json` przed usunięciem pustego wpisu powstaje osobny `reconciled-claim-NNNN.json`. Zajmuje ten sam slot i zachowuje konserwatywny debet. Algorytm przyjmuje maksymalny koszt jednego checkpointu z retry, ograniczony pozostałym limitem jednostki. Jeżeli naprawa przerwie się po zapisie tego markera, powtórzenie sprawdza ID, a kolejny worker włącza debit do historii. Przy wyczerpanym budżecie mapper zatrzymuje jednostkę. Weryfikacja czasu obowiązuje również bezpośrednio przed każdym żądaniem Vertex po oczekiwaniu na kwotę, backoff i ADC. Lokalny store służy do przygotowania i weryfikacji plików; prawdziwy Map wymaga historii zapisywanej w GitHub Releases.

## Kontrakt loader v1

`catalog.json` ma pola `schema_version`, `config`, `config_hash`, `units`, `documents`, `chunks` i pozostałe liczniki census. Każdy wpis `units[]` jest treścią opublikowanego `manifest.json`. Ma m.in. `unit_id`, `config_hash`, `input_unit_hash`, `documents`, `chunks`, `token_count` i dwa deskryptory `assets.documents` oraz `assets.chunks`. Deskryptor to `{tag, name, sha256, bytes}`. Do pobrania użyj `gh release download TAG --pattern NAME --dir DIR`. Zweryfikuj sumę pobranych bajtów przed COPY. `input_unit_hash` jest SHA-256 wpisu przygotowania. Digest całego wpisu wynikowego oblicza `core.digest(unit)`: UTF-8 JSON z kluczami sortowanymi, separatorami `,` i `:`, bez ucieczki Unicode i bez końcowego LF. Sam asset JSON ma końcowy LF, uwzględniany w jego sumie pliku.

| Dokumenty Parquet | Typ i znaczenie |
|---|---|
| `id` | String, UUIDv5 namespace profilu oraz JSON `[dataset_id, config, split, pełne ID]` |
| `source_id`, `source_dataset`, `source_config`, `source_split`, `source_revision`, `source_path` | String; pełna tożsamość pochodzenia |
| `source_row` | Int64, pozycja od zera w źródłowym pliku |
| `case_number`, `jurisdiction` | String; sygnatura (pełne ID w razie braku), `PL` |
| `court_name`, `court_level`, `decision_date`, `publication_date`, `title`, `summary` | String nullable; daty ISO `YYYY-MM-DD` |
| `full_text` | String, pełny niezmieniony tekst |
| `metadata` | String JSON, pozostałe kolumny źródłowego rekordu, w tym źródłowe ID, daty i pola ekstrakcji |

| Chunki Parquet | Typ i znaczenie |
|---|---|
| `id`, `document_id` | String UUID; chunk UUIDv5 względem dokumentu, wersji chunkera, indeksu i offsetów |
| `chunk_index` | Int32, pozycja od zera w dokumencie |
| `chunk_text`, `language` | String, dokładny wycinek źródła i `pl` |
| `byte_start`, `byte_end` | Int64, półotwarty zakres bajtów UTF-8; oba offsety na granicach znaków |
| `token_count` | Int32, faktyczny licznik modelu z odpowiedzi Vertex |
| `embedding` | `fixed_size_binary[1536]`, 768 kolejnych liczb IEEE-754 binary16 little-endian po L2. Konwertuj na format sieciowy pgvector podczas COPY |

## CPU E5: osobny census, trwałe wyniki i rzeczywista bramka UI/RAG

Workflow **Public CPU corpus census and Map** (`cpu-corpus-release.yml`) obsługuje
jawny profil `intfloat/multilingual-e5-base` / `e5-base-768-onnx-int8-v1`.
Ma osobny hash konfiguracji i własne tagi Prepare, Map oraz katalogów.
Nie używa census ani wektorów Vertex. Dotychczasowy workflow Vertex i jego
ograniczenia finansowe pozostają oddzielne.

Po pomyślnym hosted benchmarku można przygotować CPU `census` i trzy jednostki
`pilot`. Pełna faza `wave` wymaga ukończonego, immutable katalogu tego pilota,
rzeczywistych pomiarów oraz **wykonanego testu UI/RAG ze zgodnym zdalnym
encoderem zapytań**. Darmowe obliczenia nie znoszą tej bramki. Ta implementacja
nie uruchamia testów UI i nie oznacza ich automatycznie jako zaliczone.

### Zasoby i powtarzalność

- Workflow działa wyłącznie w publicznym repozytorium na standardowym
  `ubuntu-24.04`, z najwyżej 20 jobami. Nie ma Google ADC/WIF, płatnego API
  embeddingów ani dostępu do NAS.
- Fala nadal obejmuje najwyżej 200 jednostek. Każdy z 20 jobów dostaje stały
  podzbiór `units[worker_index::20]`, wyznaczony przed pomijaniem gotowych danych.
  Pilot korzysta z jednego joba i wszystkich trzech jednostek.
- Jeden proces inferencji pozostaje załadowany przez cały podzbiór i używa
  czterech dozwolonych CPU; to wariant wybrany z rzeczywistego hosted pilota.
  Pula obsługuje też eksperymentalne 2×2. **Batch zawsze wynosi 1**: dynamiczne INT8 może zależeć
  od składu partii. Jeden koordynator publikuje wyniki danego joba.
- Model, tokenizer, runtime, prefiksy, mean/L2 i kodek wynikowy są przypięte
  w konfiguracji. Limit 512 tokenów obejmuje prefiks i specials. Dla CPU
  `token_count` w Parquet pochodzi z tego tokenizera, nie z odpowiedzi Vertex.
- Checkpoint zawiera najwyżej 4096 chunków; przy końcu czasu zapisuje się
  ukończony prefiks jako `part-start-end.parquet`. Format końcowych dokumentów,
  chunków, deskryptorów i katalogów pozostaje zgodny z loaderem.
- Job ma 355 minut. Od pierwszego kroku biegnie 345 minut budżetu; przyjmowanie
  nowych tekstów kończy się dwie minuty wcześniej. Ostatnie dziesięć minut
  pozostaje na receipts i handoff. Upload używa obecnego backoff GitHuba,
  native SHA-256 i kontroli immutable Releases. Limity publikowania mogą
  wydłużyć pracę lub wymagać wznowienia.

Komenda identyfikująca profil nie ładuje modelu:

```bash
python -m scripts.corpus.cli --model intfloat/multilingual-e5-base config
```

Kod `cpu_mapping.py` nie tworzy finansowych claimów. Najpierw utrwala ukończony
Parquet i CPU `pending.json`, potem wysyła payload. Po awarii uploadu odzyskuje
dokładne bajty zamiast ponownie liczyć zapisane wektory. Zakres utracony przed
utrwaleniem może być przeliczony bez opłat za model; istniejących assetów nigdy
nie nadpisuje. Ukończone jednostki są weryfikowane i pomijane bez pobierania
wagi modelu.

### Receipt wymagany przed pełnymi falami

Ustaw zmienną repozytorium `CORPUS_CPU_PILOT_EVIDENCE` dopiero po faktycznych
testach. Poniższy szablon **celowo nie przechodzi bramki**:

```json
{
  "schema_version": 1,
  "config_hash": null,
  "pilot_sha256": null,
  "ui_smoke_passed": false,
  "rag_smoke_passed": false,
  "polish_retrieval_passed": false,
  "rag_citations_verified": false,
  "evidence_ref": null,
  "verified_at_utc": null,
  "query_encoder": {
    "execution": "remote",
    "profile_hash": null,
    "model_sha256": null,
    "tokenizer_sha256": null,
    "evidence_ref": null
  }
}
```

`config_hash` i `query_encoder.profile_hash` muszą być pełnym hashem bieżącej
konfiguracji CPU. `pilot_sha256` wskazuje dokładny SHA pliku `catalog.json`
w immutable Release pilota. Oba SHA artefaktów encodera muszą odpowiadać
konfiguracji; query musi działać poza NAS. `verified_at_utc` jest rzeczywistym
czasem w UTC, a oba `evidence_ref` wskazują zachowane dowody wykonanych testów
i tożsamości zdalnego encodera. Nie umieszczać w tym obiekcie haseł, tokenów
ani prywatnego inventory infrastruktury.

Bramka sprawdza taki receipt i komplet trzech wyników pilota z pomiarami
batch-1. Jest to jawne potwierdzenie operatora poparte wskazanym raportem,
a nie automatycznie przeprowadzony test przeglądarkowy. Brak lub niezgodność
dowodu zatrzymuje pełny Map, agregację pełnej fali oraz końcowy katalog.
Fazy `census` i `pilot` pozostają dostępne bez tego receipt.

### Wznowienie

Po zakończeniu czasu powtórz tę samą fazę/falę. Ukończone jednostki i checkpointy
są odczytywane z Releases. Jeśli job zapisał artefakt
`cpu-pending-<attempt>-<worker>`, podaj jego `recovery_run_id` oraz
`recovery_attempt`; workflow wymaga tego samego repozytorium, pliku workflow
i commitu. Każdy payload jest dodatkowo wiązany z config, jednostką i zakresem.

Receipts mają stałą nazwę bucketu w obrębie danego run, dzięki czemu ponowienie
samych nieudanych jobów zachowuje receipts już udanych jobów. Gdy krótkotrwałe
receipts wygasną, ponów całą falę — gotowe jednostki nadal nie wymagają
inferencji. Zerobajtowy `starter` w Release wymaga jawnego `repair-upload`
z jego dokładnym ID; CPU nie może tą komendą naprawiać finansowego ledgeru Vertex.

Zakończenie wszystkich fal pozwala utworzyć `catalog`; status partial nie jest
pełnym katalogiem. Korpus może następnie zostać załadowany i zindeksowany na
zewnętrznym builderze przed odtworzeniem snapshotu na NAS. Backend nadal wymaga
oddzielnej integracji z tym samym zdalnym profilem E5.
