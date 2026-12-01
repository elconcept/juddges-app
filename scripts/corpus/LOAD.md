# Load i finalizacja korpusu na Synology

Faza Load pobiera wyłącznie gotowe, niezmienne Releases. Nie wywołuje Vertex,
Google ani innego płatnego modelu. Uruchamiaj ją dopiero po opublikowaniu katalogu
pilota lub pełnego katalogu, migracji `synology-vertex` oraz sprawdzeniu pojemności
NAS-a według `deploy/synology/README.md`. Dla pełnego korpusu wymagane są pomiary
pilota i miejsce na prognozowane tabele, indeksy, WAL oraz co najmniej 50% zapasu
roboczego. Trzy jednostki pilota nie oznaczają gotowości całego polskiego zbioru.

## Workflow i wymagane ustawienia

Workflow **Corpus binary load and finalize** jest ręczny. Wszystkie zmienne i sekrety z tabeli ustaw w środowisku GitHub **synology**, wspólnym z wdrożeniem stacka. Identyfikatory endpointu i stacka, nazwa stacka oraz dane dostępowe Portainera muszą wskazywać tę samą instalację. Ma jedną wspólną grupę
concurrency dla wszystkich gałęzi, katalogów i faz. Dodatkowy advisory lock w bazie
blokuje równoległego loadera uruchomionego poza Actions. Nie zwiększaj równoległości
Load; indeksowanie Meili i utrwalanie danych już konkurują o I/O NAS-a.

| Ustawienie | Miejsce i znaczenie |
|---|---|
| `CF_DB_HOSTNAME` | Variable; osobny hostname Cloudflare Access TCP kierujący do prywatnego PostgreSQL |
| `CORPUS_DATABASE_NAME` | Variable; domyślnie `postgres` |
| `MEILI_INGEST_URL` | Variable; HTTPS do bezpośredniego gateway za Access, z końcówką `/ingest/meili/` |
| `CORPUS_DATABASE_PASSWORD` | Secret; hasło roli `juddges_loader` |
| `CF_ACCESS_CLIENT_ID`, `CF_ACCESS_CLIENT_SECRET` | Secrets; Service Token dla Access TCP i gateway ingest |
| `MEILI_MASTER_KEY` | Secret; klucz administracyjny Meili |
| `PORTAINER_URL`, `PORTAINER_ENDPOINT_ID`, `PORTAINER_STACK_ID`, `PORTAINER_STACK_NAME` | Variables; dokładna, istniejąca instalacja i standalone stack |
| `PORTAINER_API_KEY` | Secret; wymagany do uruchomienia procesu maintenance w istniejącym kontenerze PostgreSQL |
| `PORTAINER_CF_ACCESS_CLIENT_ID`, `PORTAINER_CF_ACCESS_CLIENT_SECRET` | Secrets, jeśli Portainer także jest za Cloudflare Access |

`contents: read` wystarcza do pobierania Releases. Load nie wymaga OIDC/GCP ani
uprawnień do publikowania. `MEILI_INGEST_URL` nie może wskazywać na publiczny Worker.
Wysyłka dokumentów omija jego limity CPU/body; gateway dopuszcza 96 MiB, klient
zwykle wysyła najwyżej 100 dokumentów lub około 8 MiB na request. Pojedynczy większy
dokument jest wysyłany osobno, z limitem 90 000 000 bajtów zakodowanego JSON.
Przekroczenie limitu jest błędem, bez obcinania treści. Meili musi mieć pustą
konfigurację `embedders`; loader odmawia wysyłki, gdy mogłaby ona uruchomić embedding.

Zainstalowany obraz PostgreSQL musi zawierać `/opt/juddges/corpus-indexes.sh` i
`/opt/juddges/corpus-indexes.sql`. Launcher wybiera dokładnie usługę Compose
`juddges-postgres` w podanym stacku i sprawdza przypięcie obrazu po digest. Przed
uruchomieniem helper porównuje SHA-256 swojego SQL z wersją w checkout workflow.
Przy niezgodności najpierw wdróż aktualny obraz; nie wyłączaj tej kontroli.

## 1. Ładowanie

Wybierz fazę `load`, dokładny `catalog_tag` oraz `catalog_sha256`. Katalog pilota
ma tag `corpus-v1-<config_hash>-pilot`, pełny `corpus-v1-<config_hash>-catalog`.
SHA jest sumą **bajtów assetu** `catalog.json`, łącznie z końcowym LF. To inna
wartość niż `core.digest()` jego zdekodowanego JSON. Workflow weryfikuje publikację,
immutability i SHA przed połączeniem z NAS-em.

Domyślne `max_parts=100` oznacza maksymalną liczbę jeszcze nieukończonych jednostek
w tym wywołaniu. Proces przestaje rozpoczynać nowe jednostki po 40 minutach; wrapper
ma 44 minuty, a cały job 50 minut. Po zakończeniu odczytaj JSON z podsumowania:
`completed`, `remaining`, `catalog_sha256`. Jeżeli `remaining > 0`, uruchom tę samą
fazę z identycznym katalogiem i SHA. Zielony job z checkpointem nie oznacza
`ready=true`. Uruchamiaj kolejny workflow po zakończeniu poprzedniego; GitHub może
zastąpić oczekujący run w tej samej grupie concurrency.

Pierwsze rozpoczęcie run zapisuje w prywatnym schemacie `juddges_corpus` dokładny
katalog, jego SHA, oczekiwane digests manifestów części, faktyczne definicje HNSW/GIN
na `judgments` i `document_chunks` oraz oryginalne opcje obu tabel. Usuwane są tylko
HNSW i GIN tych tabel. B-tree, indeksy unikalne, GiST oraz indeksy innych tabel
pozostają. Korpus ma `ready=false` podczas ładowania.

Każda jednostka ma najwyżej 1000 dokumentów, 20 000 chunków i 64 MiB wejścia według
profilu. Jej oba assety są sprawdzane przed COPY. Loader kontroluje schemat Parquet,
rzeczywistą liczbę wierszy, rewizję, konfigurację i model, UUID, pełne źródłowe ID,
daty, metadane JSON, kolejność chunków, rodzica, dokładne granice/wycinki UTF-8,
tokeny oraz 768 skończonych wartości o normie L2 bliskiej 1 po FP16.

`psycopg3 COPY ... FORMAT BINARY` zapisuje do tymczasowych tabel. Zarejestrowany
adapter `HalfVector` konwertuje little-endian FP16 z Parquet do sieciowego formatu
pgvector. `set_types()` określa UUID, `int4`, `int8`, daty, JSONB i `halfvec`;
małe liczby nie mogą przypadkiem otrzymać 16-bitowego kodowania. Merge dokumentów,
chunków i `parts.pg_loaded=true` jest jedną transakcją.

Wszystkie oryginalne pola metadata pozostają dostępne. Dodawane są
`metadata.corpus_config_hash` oraz `metadata.corpus_provenance` ze źródłowym
dataset/config/split/revision/path/row. Konflikt tych zastrzeżonych nazw zatrzymuje
jednostkę. `judgments.embedding` zawiera znormalizowaną średnią jej chunków dla
starszych RPC; dokładnie zerowa suma daje NULL, a prawidłowe wektory chunków nadal
pozostają dostępne. Nieoznaczony rekord curated może mieć ten sam source ID pod
innym UUID; kolizje UUID lub źródłowego ID w oznaczonym korpusie są błędem.

Autovacuum jest wyłączane **wewnątrz transakcji COPY** i przywracane przed jej
commitem. Rollback, zerwane połączenie lub zabicie backendu PostgreSQL cofają także
DDL opcji. Pomiędzy jednostkami i jobami autovacuum ma oryginalne ustawienia.

Po commicie PostgreSQL klient dodaje/zastępuje dokumenty w Meili po UUID `id`, bez
wektorów. Czeka na `succeeded` wszystkich tasków, dopiero wtedy zapisuje
`meili_loaded=true`. Przy błędzie Meili ponowienie wysyła te same UUID; nie wykonuje
drugiego COPY. Część z obiema flagami i tym samym digestem jest pomijana. Inny digest
lub konfiguracja przy tym samym identyfikatorze zawsze powoduje odmowę.

## 2. Finalizacja, także gdy HNSW buduje się przez wiele godzin

Po `remaining=0` uruchom fazę `finalize` z tym samym tagiem/SHA. Runner sprawdza
kompletność rejestru i bieżącą liczność Meili, a następnie zleca przez Portainer
**detached Docker exec w istniejącym kontenerze PostgreSQL**. Nie tworzy usługi ani
demona. Proces działa jako użytkownik systemowy `postgres`, lecz `psql` loguje się
rolą `juddges_loader`, używając hasła już obecnego w środowisku kontenera.

Helper ponownie uzyskuje globalny advisory lock i weryfikuje dokładny katalog,
profil, każdą oczekiwaną sumę manifestu, obie flagi każdej części oraz rzeczywiste
liczniki PostgreSQL. Odtwarza zapisane indeksy pojedynczo, w oddzielnych transakcjach.
Istniejący poprawny indeks pomija, a niezgodną definicję odrzuca. Limit pamięci
`maintenance_memory_mb` to 16–512 MiB, domyślnie 256; równoległe procesy maintenance
są wyłączone. Następnie przywraca opcje tabel i wykonuje oba `VACUUM ANALYZE`
poza transakcjami. Dopiero po wszystkim ustawia `maintenance_complete=true`.

Ten lokalny proces nie ma krótkiego `statement_timeout`, więc pojedynczy HNSW może
budować się dłużej niż job Actions. Runner tylko sprawdza stan przez najwyżej
40 minut. Jeśli po `maintenance-started` zwróci `maintenance-pending`/`checkpoint`,
proces w kontenerze **nadal pracuje**. Deadline może także upłynąć podczas kontroli
przed startem lub po ukończeniu maintenance; taki checkpoint wymaga kolejnego
`finalize`. Powtórz tę fazę, aby odczytać postęp i wykonać końcową kontrolę.
Kolejne wywołanie nie restartuje procesu trzymającego lock. Nie uruchamiaj nowego
Load i nie restartuj kontenera w trakcie dużego indeksu.

Po ukończeniu maintenance Python ponownie sprawdza zestaw części, sumy, dokładne
liczniki PostgreSQL i Meili oraz wszystkie wymagane indeksy. Włącza synchronizację
commitu, a dopiero potem zapisuje `profile.ready=true` i status run `ready`.
Sam helper SQL nigdy nie udostępnia korpusu jako gotowego. Ponowne `load` po
ukończeniu wszystkich części PostgreSQL zachowuje odtworzone indeksy — retry
dotyczące wyłącznie Meili nie potrzebuje COPY.

Kontrole przed startem i po maintenance mają jeden wspólny deadline. Każdy
odczyt/licznik PostgreSQL oraz request/task Meili używa pozostałego czasu; jest
on sprawdzany również w transakcji zapisu ready. Wyczerpanie czasu daje checkpoint
i zachowuje ukończone maintenance. Czas pełnych końcowych countów po VACUUM trzeba
zmierzyć w pilocie/na rzeczywistym NAS-ie. Jeśli przekracza całe okno poll, należy
zbadać plan zapytań i wydajność odczytu; lokalne testy małych danych nie dowodzą,
że pełny scan zmieści się w40min. Bramka dokładnej liczności pozostaje obowiązkowa.

Jeżeli kontener lub PostgreSQL zrestartuje się podczas budowy, aktualnie budowany
indeks musi rozpocząć się od nowa. Indeksy ukończone wcześniej pozostają checkpointami.
Prywatny log procesu jest w `$PGDATA/corpus-maintenance/<run_id>.log`. Zawiera
operacje SQL i błędy, bez haseł. Sprawdź błąd/dostępne miejsce, po czym ponów
`finalize` z niezmienionym katalogiem. Nie oznaczaj flag ani `ready` ręcznie.

## Polecenia lokalne i diagnostyka

W runnerze wystarcza osobny zestaw zależności Python 3.12:

```bash
python -m pip install -r scripts/corpus/requirements-load.txt
python -m scripts.corpus.load --catalog-tag "$CATALOG_TAG" \
  --catalog-sha256 "$CATALOG_SHA256" --verify-only
python -m scripts.corpus.load --catalog-tag "$CATALOG_TAG" \
  --catalog-sha256 "$CATALOG_SHA256" --max-parts 100 --max-seconds 2400
python -m scripts.corpus.maintenance --catalog-tag "$CATALOG_TAG" \
  --catalog-sha256 "$CATALOG_SHA256" --maintenance-memory-mb 256 --max-seconds 2400
```

Poza Actions ustaw także `GITHUB_REPOSITORY`, `GITHUB_SHA`, `GH_TOKEN` oraz
zmienne libpq `PGHOST=127.0.0.1`, `PGPORT`, `PGDATABASE`, `PGUSER=juddges_loader`,
`PGPASSWORD`. Tunel `cloudflared access tcp` musi już działać na loopback.
Workflow przypina wersję 2026.5.1 i sprawdza natywny SHA assetu GitHub; token przekazuje
przez `TUNNEL_SERVICE_TOKEN_ID`/`TUNNEL_SERVICE_TOKEN_SECRET`, nigdy w argv. Test
połączenia wykonuje prawdziwe `SELECT current_user,1`, nie sam odczyt portu.
`--local-store DIR` wykorzystuje taki sam kontrakt w katalogu testowych Releases.

`python -m scripts.corpus.finalize` pozostaje synchronicznym narzędziem do małych
lokalnych prób/pilota. Produkcyjny workflow używa `scripts.corpus.maintenance`,
ponieważ długi pojedynczy indeks i VACUUM muszą przeżyć koniec joba.

Testy `tests/deployment/test_corpus_loader.py` korzystają z rzeczywistego PostgreSQL
16 i pgvector, pełnej migracji oraz roli loadera. Wymagają
`JUDDGES_TEST_DATABASE_URL` do **wyłącznie testowego serwera loopback** i `psql` w
PATH. Tworzą/usuwają własne bazy testowe. Nie kieruj ich do wdrożonej bazy.
HTTP Meili i Portainer jest zastąpiony lokalnymi transportami testowymi; prawdziwy
smoke test Access, NAS, Meili, Portainer i UI nadal wymaga uruchomionego środowiska.


Po rozpoczęciu pełnego Load bazowy profil wskazuje `current_run_id` pełnego katalogu. Wznowienie Load, przywracanie opcji, finalizacja i proces SQL w kontenerze sprawdzają ten identyfikator oraz katalog pod blokadą zapisu. Kolejny katalog może rozszerzyć ukończony katalog o nowe jednostki, zachowując dokładne manifesty poprzednich jednostek. Powtórzenie finalize starego pilota pozostawia stan pełnego katalogu bez zmian.
