# JuDDGES — wyniki implementacji i weryfikacji

## Stan bieżący: 2026-12-01

Przygotowany kod i pełny bezpłatny census pozostają zachowane. Dostęp do
narzędzi zarządzania działa, fork został utworzony, trwa publikacja wersji
publicznej i pomiar dodatkowego wariantu CPU. Aplikacja ani pełny korpus nie
zostały jeszcze uruchomione na docelowych usługach. Szczegóły kont i bieżącej
infrastruktury operatora nie są publikowane.

## 1. Zakres przygotowanego wdrożenia

- Vercel dla rzeczywistego Next.js 16.4.6 z SSR, sesjami Supabase i 110
  handlerami serwerowymi; Pages dla dokumentacji i postępu ingestu.
- Osiem stałych usług: PostgreSQL, GoTrue, PostgREST, nginx, Meilisearch,
  FastAPI, Celery solo i Redis. Migrator kończy pracę. Brak lokalnego modelu,
  pełnego Supabase, Beat i budowania obrazów na NAS-ie.
- Obrazy amd64/Bookworm i przypięte wersje/digesty; istniejący cloudflared,
  unikalne aliasy w jego sieci, nowe trasy po rzeczywistym inventory.
- Worker z CORS, prywatnym Access Service Tokenem, zachowaniem JWT/RLS,
  przekazywaniem SSE i brakiem cache danych użytkownika.
- Vertex 768 i natywny Gemini RAG; zgodność modelu sprawdzana przed płatnym
  zapytaniem. Fizyczne halfvec w czterech kolumnach, pełny PostgreSQL search v2,
  oryginalne ID NSA i dokładny pełny tekst.
- Source-once Prepare, census, pilot, ograniczony Map, niezmienne Releases,
  binarne COPY, osobne potwierdzenia PostgreSQL/Meili i blokady czytelnik/loader.
- Odłączone indeksowanie HNSW/GIN i VACUUM w istniejącym kontenerze PostgreSQL;
  dokładna kontrola manifestów/liczników/indeksów przed `ready=true`.

## 2. Pełny korpus i budżet

Zmierzono 60/60 wybranych źródeł, **2 691 850 orzeczeń**, w tym osiem
raw-only i **20 orzeczeń z pustą treścią**.
Powstało **27 242 694 chunków** w **2 719 jednostkach**.
Wszelkie liczniki, oryginalne ID pustych rekordów, hash profilu i źródła są w
[raporcie korpusu](evidence/corpus.md) oraz jego JSON/gzip.

| Scenariusz dla całego korpusu | Obliczona wartość |
|---|---:|
| Online, policzone wejściowe znaki bez białych znaków | 953,23 USD |
| Prawdziwy provider batch, te same znaki, bez retry | 762,58 USD |
| Online, wszystkie wejściowe znaki jako konserwatywna podstawa | 1 111,78 USD |
| Online, wszystkie znaki + 20% rezerwy liczonej osobno dla każdej jednostki | 1 334,14 USD |
| Wykonane płatne żądania / rzeczywisty wydatek tego zadania | 0 / 0 USD |

Stawka `text-multilingual-embedding-002` wynosi 0,000025 USD / 1000 znaków
online oraz 0,000020 USD / 1000 znaków w provider batch. To taryfa znakowa,
nie tokenowa. Równoległe asynchroniczne `predict` w tym kodzie są rozliczane
online; wiersz batch jest porównaniem cen, a nie opisem zaimplementowanej ścieżki.
Wartości wynikają z pełnego pomiaru fragmentów wraz z overlapem, nie z próbki.
Nie obejmują czatu RAG ani faktury dostawcy. Dokładne liczniki oraz trzy scenariusze online są w
`local-census-measurement.json`. Porównanie prawdziwego batchu wynika z jego
licznika znaków niebiałych × 0,000020 / 1000 = 762,58271454 USD.

Cały zbiór w tym profilu Vertex przekracza zarówno główny kredyt 300 USD,
jak i deklarowane łącznie 500 USD. Pełny Map pozostaje zablokowany. Kod zachowuje skonfigurowany podział głównego budżetu 300 USD:
270 USD na embeddingi i 30 USD rezerwy, bez samoczynnego zwiększenia wydatków.
Nie potwierdzono, czy wskazane kredyty są uprawnione do tego SKU. Zgodnie z
aktualnymi warunkami Google data rejestracji lub upgrade od 2026-11-16 ma
znaczenie dla wyłączenia dawnych usług Vertex AI z Welcome credit. Kredytu
AI Pro nie uznaje się automatycznie za środki tego samego projektu.

**Zmiana overlapu nie domknie puli 500 USD dla tego modelu Vertex.** Z pełnego pokrycia tekstu wynika
dolna granica źródłowych znaków niebiałych:
`nonspace_input − (all_input_characters − source_text_characters)` =
**34 390 775 137**. Nawet przy zerowym overlapie i bez retry daje
to co najmniej **859,77 USD online** lub
**687,82 USD w provider batch**. To matematyczna granica
dolna, nie nowy dokładny pomiar źródłowych białych znaków. Różnica liczby
wszystkich znaków jest maksymalną liczbą niebiałych znaków dodanych przez
powtórzenia, więc można ją odjąć od wejściowego licznika niebiałych znaków.


### Wariant do dalszej weryfikacji

W dokumentacji Google zidentyfikowano tańszego kandydata:
wbudowany BigQuery `embeddinggemma-2` — 768 wymiarów, 8192 tokenów i
0,02 USD / milion tokenów wejścia plus obliczenia BigQuery, bez opłat
Agent Platform. Wymaga osobnego liczenia tokenów, sprawdzenia kredytu,
eksportu, jakości i latencji oraz nowego adaptera i profilu. Nie wykonano
takiego pilota ani nie potwierdzono kosztu całkowitego poniżej 500 USD.
Przekroczenie budżetu obecnego profilu Vertex nie dowodzi nieopłacalności
każdej alternatywy Google. Szczegóły: [wariant BigQuery](evidence/budget-alternative.md).


`halfvec(768)` ma 1544 B wartości wraz z nagłówkiem typu; sam ciąg FP16 ma 1536 B.
Zmierzony korpus zawiera **27 242 694 chunków**: ich wartości `halfvec` zajmą
**42 062 719 536 B (42.063 GB; 39.174 GiB)** przed narzutem tabeli i indeksów. Loader wyznacza również
wektor dokumentu jako znormalizowaną sumę jego chunków. Górna granica tych
wartości to **4 156 185 520 B (4.156 GB; 3.871 GiB)**; jest to granica, ponieważ zerowa suma daje NULL.
Łączna granica wartości wektorów dokumentów i chunków wynosi
**46 218 905 056 B (46.219 GB; 43.045 GiB)**.

To nie jest rozmiar PostgreSQL ani wymagane wolne miejsce NAS-a. Tekst, JSON,
TOAST, tabele, HNSW, GIN, B-tree, WAL, tymczasowe pliki i Meilisearch mają własny
narzut. Rzeczywiste `pg_table_size`, `pg_indexes_size`, katalogi Meili i szczyt
budowy wymagają pilota na wybranym wolumenie. Nie zmierzono sumy całego JSON
Meili; sprawdzono każdy dokument i jego limit.

Względem `vector(1536)` (6152 B) wartość jest około 4× mniejsza. Rzeczywisty
upstream przechowuje `vector(1024)` (4104 B), więc oszczędność samej wartości
wynosi 2,66×. Upstreamowy HNSW już używa `halfvec(1024)` (2056 B): zmiana na
768 zmniejsza jego część wektorową o około 25%, bez takiej gwarancji dla całego
grafu. Nie zakłada się, że cały indeks zmieści się w RAM.

## 3. Rzeczywiste wyniki weryfikacji

Nie należy sumować ponownych przebiegów tych samych przypadków.

| Zakres | Wynik | Granica dowodu |
|---|---:|---|
| Provider, Gemini, RAG, search v2 i synchronizacja backendu | 379 passed, 35,09 s | Płatne HTTP zastąpiono kontrolowanymi transportami |
| Migracje, RPC/RLS, RAG, COPY, odzyskanie, finalizacja, brama i modele | 49 passed, 30,77 s | Rzeczywiste PostgreSQL 16.16, pgvector 0.8.2, nginx 1.28.0 i Compose 2.39.4; zdalne API mają transporty testowe |
| Search API po poprawce dokładnie pustego tekstu | 46 passed | Ponowny przebieg powiązanego zestawu, nie dodatkowe 46 do wcześniejszych 379 |
| Prepare/Map, koszt, Unicode, manifesty, odzyskanie i planowy cutoff | 37 passed | Bez płatnego API; symulowane błędy transportu i kontrolowany zegar |
| Worker Cloudflare | 6 passed | Routing, tożsamość, no-store, redirect i SSE przed zamknięciem strumienia |
| Preflight i Portainer | 13 passed | Lokalne scenariusze filesystem/API; brak prawdziwego NAS-a |
| Meilisearch 1.49.0 | Smoke przeszedł | Prawdziwy indeks, usunięcie TEI, tekstowy upsert, zachowanie znacznika kompletności |
| GoTrue + PostgREST + PostgreSQL | Smoke przeszedł | 88 migracji w tym przebiegu, dwa logowania, izolacja czatów, refresh, logout. Obecny kod ma 89 migracji; nową kontrolę current-run obejmuje zestaw 49 testów |
| Frontend Next.js | Produkcyjny build przeszedł | 202 strony statyczne i trasy serwerowe; brak wdrożonego UI |

Rzeczywisty nginx → Uvicorn → FastAPI → PostgreSQL odczytuje escaped ID NSA
z początkowym `/doc/`. Testy stale-pilot przed pierwszą nową częścią, podczas
ładowania i po pełnej finalizacji pozostawiają nowy run bez zmian. Zabicie sesji
w triggerze cofa COPY i zmianę autovacuum. Migracja blokuje tabele przed
sprawdzeniem starych wektorów; test dwóch połączeń potwierdza brak wyścigu.
Odłączony psql kontynuuje indeksowanie po zakończeniu pollingu.

Wspólne kontrakty i pełny przegląd wykryły sześć problemów poprawionych w
`79c4b76`. Jedyny końcowy przegląd ograniczony do poprawek zaakceptował te
przypadki i wykrył przerwanie opłaconej grupy przy planowym cutoff.
Poprawka w `b328eaf` zamyka dopuszczanie nowych żądań po 38 minutach od pierwszego kroku macierzy, 120 sekund przed wewnętrznym terminem 40 minut, i ogranicza każde wysłane żądanie do 70 sekund i utrwala ukończone odpowiedzi wraz z liczbą prób. Regresja 64 fragmentów zatrzymuje się po 40 i 45, wznawia na świeżych workerach i kończy z jednym wysłaniem każdego tekstu oraz jedną pierwotną rezerwacją. Stara generacja odzyskiwania jest odrzucana; utracona odpowiedź zużywa zachowaną rezerwę retry. Zewnętrzny limit joba wynosi 50 minut, zostawiając czas na przekazanie artefaktu odzyskiwania.
Root sprawdził tę konkretną poprawkę i regresję; nie deklaruje się nowego
pełnego niezależnego przeglądu wszystkich późniejszych zmian.

Nie zweryfikowano faktycznej retencji artefaktu Actions, zdalnych Releases,
IAM i działania płatnego dostawcy. Nagła utrata runnera przed utrwaleniem
odpowiedzi może pozostawić niejednoznaczny wydatek. Mapper zatrzymuje taki
przypadek; nie przelicza go automatycznie ani nie podnosi budżetu.

## 4. Polecenia odtwarzające

Testy bazy wymagają osobnego pustego PostgreSQL 16/pgvector 0.8.2 na loopback,
klienta psql, nginx i Compose. Fixture tworzy i usuwa testowe bazy; adres nie
może wskazywać na bazę aplikacji.

```bash
export JUDDGES_TEST_DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5432/postgres
export PYTHONPATH=.:backend
export LITELLM_LOCAL_MODEL_COST_MAP=true
uv run --project backend --locked --with-requirements scripts/corpus/requirements-load.txt \
  python -m pytest tests/deployment -q --tb=short
uv run --project backend --locked --with-requirements scripts/corpus/requirements-load.txt \
  python -m unittest discover -s scripts/corpus/tests
node --test deploy/edge/worker.test.mjs
python -m unittest discover -s deploy/synology/tests
```

## 5. Faktyczne otwarte warunki — aktualizacja 2026-12-01

1. Narzędzia zarządzania są już dostępne. Wykonano odczyt wymaganej konfiguracji
   i utworzono publiczny fork; publikacja kodu i pilot CPU są kontynuowane.
   Prywatne dane kont i infrastruktury pozostają poza publicznym raportem.
2. Nie potwierdzono jeszcze uruchomienia aplikacji, pełnego Map, publikacji
   gotowego korpusu ani rzeczywistego UI/RAG na docelowych usługach.
3. Pełny koszt dotychczasowego profilu Vertex przekracza skonfigurowany limit.
   Bezpłatny wariant CPU jest mierzony oddzielnie i wymaga własnego profilu,
   ponownego census oraz zgodnego zewnętrznego encodera zapytań.
4. 63 przeglądarkowe kontrakty pozostają nieuruchomione; produkcyjny build
   frontendu nie zastępuje testu w przeglądarce.
5. Cały upstreamowy unit suite nie ma zielonego wyniku. Powyżej wykazano
   konkretne zakończone zestawy; nie sumować pokrywających się uruchomień.
6. Rzeczywiste obrazy, starszy kernel, routing i UI nadal wymagają smoke testu.
7. Preferowany jest zewnętrzny build ciężkich indeksów i sekwencyjne odtworzenie
   gotowych danych na NAS. Wymaga to czystego seed bez prywatnych danych,
   identycznych wersji obrazów i osobnego bootstrapu danych dostępowych.

## 6. Decyzje podjęte w toku pracy i ich koszt

1. Równoległe implementacje miały rozłączną własność plików i jednego autora
   commitów. Koszt ewentualnej pomyłki: dodatkowa integracja; sprawdzono wspólne
   kontrakty i wykonano niezależne przeglądy.
2. Chunker 1800 B UTF-8 / overlap 160 B nie wymaga niedostępnego dokładnego
   tokenizera Vertex. Koszt: więcej chunków i miejsca niż potencjalnie większy
   profil po kalibracji; policzono pełny wpływ przed wydatkiem.
3. Dla wspólnych ID wybrano korpus kanoniczny i dodano osiem raw-only.
   Koszt: historyczne warianty tekstu nie są osobnymi dokumentami; przypięte
   rewizje umożliwiają dalsze porównanie.
4. Ext4 pozostaje dopuszczony; `+C` obowiązuje tylko na Btrfs zgodnie ze
   specyfikacją. Koszt: rzeczywista wydajność wybranego wolumenu jest niezmierzona.
   Nie wykonano konwersji filesystemu ani zmiany istniejących danych.
5. Dokładnie puste teksty są dokumentami z metadanymi, bez chunków/embeddingów,
   w nowym wersjonowanym profilu. Koszt: brak dopasowań semantycznych z treści,
   której źródło nie zawiera; ID i metadane pozostają zachowane.

Instrukcje: [README](README.md), [Load](../../scripts/corpus/LOAD.md),
[Prepare/Map](../../scripts/corpus/README.md), [plan](../../DEPLOYMENT_PLAN.md),
[pełny census](evidence/corpus.md).
