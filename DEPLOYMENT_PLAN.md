# JuDDGES — free-tier compute / minimal Synology deployment

> **For agentic workers:** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement the tasks below. Track executable steps with checkboxes. The user's instruction expressly authorizes immediate execution after saving this plan; no additional design approval is needed.

**Goal:** Uruchomić prywatny, funkcjonalny JuDDGES z pełnym polskim korpusem, przenosząc frontend, budowanie obrazów, przygotowanie danych i embedding poza DS1821+.

**Architecture:** Vercel zachowuje Next.js i jego API. Cloudflare Worker przekazuje żądania do istniejącego tunelu i stosu obsługującego dane: PostgreSQL/pgvector, PostgREST, GoTrue, router HTTP, Meilisearch, FastAPI, Redis oraz pojedynczy Celery. Publiczne GitHub Actions wykonują przygotowanie korpusu, embeddingi CPU i buildy. Zewnętrzny builder wykonuje binarne COPY, indeksowanie Meili, HNSW/GIN oraz końcowe utrwalenie PostgreSQL. NAS otrzymuje gotowy publiczny korpus przez sekwencyjne odtworzenie i służy do obsługi zapytań. Encoder zapytań również działa poza NAS-em.

**Tech Stack:** PostgreSQL 16 + pgvector >=0.8, `halfvec(768)`, Python 3.12 Bookworm, obecny Next.js 16.4.6, kandydat CPU E5/ONNX i zgodny zdalny query encoder, natywny klient Gemini dla RAG, PyArrow, psycopg3, Cloudflare Workers, GitHub Actions/Releases. Dotychczasowy profil Vertex zachowuje osobną tożsamość i swoje warunki kosztowe.

**Spec:** [deploy/specs/USER_REQUIREMENTS.md](deploy/specs/USER_REQUIREMENTS.md)

**Stan bazowy:** upstream `pwr-ai/juddges-app`, commit `018a6cd3d28b8110ac486a2ed421163e43bd9572` z 2026-11-29. Rekonesans i rozpoczęcie pracy: 2026-11-30. Gałąź lokalna: `deploy/synology-vertex`.

**Aktualny priorytet, 2026-12-01:** homelab i eksperymenty, maksymalne wykorzystanie darmowych zasobów oraz minimalne obciążenie Synology. Wolny RAM/dysk NAS-a jest wyłącznie warunkiem ochrony istniejących usług, a nie budżetem do wykorzystania. Buildy, przygotowanie korpusu oraz embeddingi dokumentów i zapytań pozostają poza NAS-em. Sprawdzamy także budowanie ciężkich indeksów poza NAS-em i sekwencyjne odtworzenie gotowych danych.

**Stan wykonania, 2026-12-01:** kod Tasks 1–4 i pełny census dotychczasowego chunkera są zachowane. Publiczny snapshot aplikacji `b6eb297ef1c869c3e0a1819a5c195033720d614f` jest opublikowany i ma zweryfikowane drzewo. Osobne repo `elconcept/juddges-compute` uruchomiło rzeczywisty pilot CPU (run `46575739155`) oraz build/smoke (run `46577678502`). Po poprawieniu hasła jednorazowej roli CI przeszło 49 testów integracyjnych PostgreSQL/RAG/COPY, 37 testów korpusu i 13 testów wdrożenia. Trwa build obrazów i pomiar CPU; wyników tych etapów jeszcze nie zatwierdzono. Nie uruchomiono nowych usług ani przetwarzania na NAS. Starsze szczegóły pozostają historycznym zapisem w [VERIFICATION.md](deploy/synology/VERIFICATION.md).

### Korekta finansowania i ścieżka CPU — 2026-12-01

Szczegółowy plan adaptera i wznowień: [CPU implementation](deploy/CPU_IMPLEMENTATION_PLAN.md).
Zgodny encoder zapytań poza NAS-em: [remote query implementation](deploy/REMOTE_QUERY_PLAN.md).

Szczegóły kont i finansowania są prywatną konfiguracją operatora, poza publicznym repozytorium. Obowiązuje skonfigurowany limit operacyjny 270 USD. Brak podglądu salda przez interfejs zarządzania nie blokuje bezpłatnych przygotowań ani CPU Actions. Nie utożsamiamy liczby projektów z liczbą kont i nie dopisujemy nieznanych kwot.

Wariant CPU jest dodatkową, poważnie ocenianą ścieżką. Nie podmieniamy modelu w istniejących wektorach. Każdy nowy model/tokenizer ma własny profil, census i zgodny encoder zapytań uruchamiany poza Synology.

- [x] Utworzyć publiczny fork i gałąź od istniejącego, przypiętego commitu bazowego.
- [x] Rozpocząć rzeczywisty benchmark CPU na przypiętym publicznym pliku NSA i modelu 768D, bez API embeddingowego oraz bez obcinania tekstu.
- [x] Zapisać kompletny pomiar lokalny, manifest kandydata i odtwarzalny workflow; opublikować kod i zweryfikować zgodność drzewa Git. Pomiar lokalny nie zastępuje hosted pilota.
- [ ] Uruchomić mały pilot na rzeczywistym standardowym runnerze Actions, sprawdzić CPU/ISA, pamięć, szybkość, query latency i odchylenie INT8 względem FP32.
- [ ] Na podstawie pomiaru przygotować mapper CPU: maksymalnie 20 jobów, checkpoint przed limitem sześciu godzin, kolejne fale bez ponownego liczenia zakończonych jednostek, trwałe wyniki w Releases.
- [ ] Użyć tego samego przypiętego encodera dla zapytań poza NAS-em; dobrać hosting z dostępnego free tier lub środków promocyjnych.
- [ ] Zbudować PostgreSQL/Meili na jednorazowym zewnętrznym workerze i przenieść gotowy, pozbawiony prywatnych danych snapshot korpusu na NAS. Zachować identyczne wersje obrazów, pełny spójny PGDATA po czystym zamknięciu, natywny snapshot Meili i ledger migracji. Przy pierwszej instalacji odtwarzać wyłącznie do nowych pustych ścieżek.

Konkretny dokument analizy Gemini dotyczący tego pomysłu nie został jeszcze odnaleziony. Nie utożsamiamy z nim analizy innego projektu. Propozycję użytkownika sprawdzamy bez oczekiwania na ten dokument.

## Global Constraints

- Jedno wdrożenie hobbystyczne; minimalizować CPU, RAM i losowe I/O NAS-a. Obrazy buduje wyłącznie Actions, nigdy NAS.
- DS1821+: Linux `4.4.302+`, x86_64/AVX2. Własne obrazy na Debian 12 Bookworm. Sprawdzić bazę każdego obrazu zewnętrznego; wyjątek dla sprawdzonego statycznego binarium wymaga rzeczywistego smoke testu na DSM.
- Korzystać z istniejącej sieci i demona `cloudflared`; nie zmieniać istniejących tras innych usług. Nie otwierać portu PostgreSQL na hoście.
- Dla pustych katalogów baz na Btrfs: `chattr +C`, następnie `lsattr`; wykonać przed pierwszym zapisem. Nie obiecywać usunięcia CoW z istniejących plików.
- Wektory zapisywać fizycznie jako `halfvec(768)`, nie tylko w indeksie wyrażeniowym. Jedna wersja modelu, wymiarów, normalizacji i chunkera na cały przebieg i zapytania.
- Pełny korpus obejmuje `pl-court` i `pl-nsa`; nie filtrować po roku, sądzie czy kategorii. Nie skracać identyfikatorów i nie używać samej sygnatury jako klucza unikalnego.
- Map: maksymalnie 20 jobów; Load: domyślnie 1, bezwzględnie maksymalnie 2. Jedna macierz maksymalnie 256 pozycji; używać fal po 200.
- Żaden sekret nie może trafić do repo, raportów, logów, artefaktów ani kodu przeglądarki. Dane wejściowe i wyjściowe korpusu mogą być publicznymi assetami, zgodnie ze zleceniem.
- Nie uruchamiać pełnej macierzy przed pomyślnym smoke testem obejmującym UI. Nie wywoływać płatnego API przed potwierdzeniem rzeczywistego uprawnienia kredytu i zamknięciem kalkulacji kosztu.
- Finansowanie ustala prywatna konfiguracja operatora. Zachować skonfigurowany limit operacyjny 270 USD i 30 USD rezerwy. Wariant CPU Actions nie potrzebuje bramki budżetu płatnego API Vertex.

## Review Focus

1. Identyfikatory NSA zawierają `/`; pełny tekst musi być dostępny bez kolizji, skracania i pomylenia sygnatur.
2. Ponowienie joba po utracie połączenia nie może przeliczyć zakończonej paczki ani duplikować wierszy; status gotowości wymaga wszystkich paczek i zakończonego indeksowania Meili.
3. Nieprawidłowy wektor, automatyczne obcięcie tekstu lub inny model muszą zatrzymać paczkę, a nie tworzyć częściowo poprawną bazę.
4. Użytkownik nie może podrobić nagłówków Access/BACKEND_API_KEY przez publiczny Worker; Service Token nie zastępuje uwierzytelnienia aplikacji ani RLS.
5. Awaria podczas COPY/finalizacji musi pozostawić odtwarzalny stan oraz przywrócić autovacuum; pełnej bazy nie wolno oznaczyć jako gotowej po pominięciu choć jednej paczki.

## 1. Ustalenia rekonesansu

### Kod aplikacji

- Lockfile frontendu zawiera Next 16.4.6; istnieje 110 handlerów serwerowych, `@supabase/ssr`, middleware odświeżające sesję, logowanie, zaproszenia i odzyskiwanie hasła. Statyczny eksport wymagałby przebudowy: wybieram Vercel, Pages pozostaje dla dokumentacji/statusu.
- Zalogowani użytkownicy domyślnie używają `/search/v2` i Weaviate. Oba endpointy (`POST /search/v2`, `GET /search/v2/judgments/{judgment_id:path}`) otrzymają alternatywny silnik PostgreSQL dla tego wdrożenia.
- Obecne embeddingi zestawu curated to BGE-M3/TEI, 1024 wymiary. Tabele przechowują FP32, a indeks chunków już używa `halfvec(1024)`. Zmiana samego klucza OpenAI nie zmienia tej ścieżki.
- Zachować GoTrue + PostgREST i istniejące UUID/RLS. Nie ma wymaganej ścieżki Supabase Storage/Realtimed/Edge Functions; nie uruchamiać ich, Konga, Studio ani analityki Supabase.
- Istnieje 87 migracji. Bootstrap potrzebuje prawdziwego `auth.users` utworzonego przez GoTrue, ról `anon`/`authenticated`/`service_role` i funkcji `auth.uid()`/`auth.role()` czytających `request.jwt.claims`.
- Aktualny `scripts/ingest_judgments.py` filtruje i próbkuje dane, skraca identyfikatory oraz używa nieodpowiedniego klucza konfliktu. Nowy pipeline będzie osobnym modułem `scripts/corpus/`.
- Celery ma używane kolejki `extraction`, `maintenance`, `celery`. Zachować pojedynczy proces solo. Nie uruchamiać stale Beat z masową synchronizacją co osiem godzin. Harmonogram zewnętrzny może wyzwalać wybrane zadania administracyjne.
- Lokalny Redis na Bookwormie upraszcza broker, cache i sesje gościa. Upstash nie daje istotnej oszczędności wobec ograniczeń/pollingu Celery i wymagałby dodatkowej zgodności brokerów.
- Sentry i Resend są już w kodzie. Tavily nie ma gotowej integracji: nie dodawać zbędnej funkcji tylko po to, aby użyć konta.

### Korpus — fakty zmierzone przez Hub API i stopki Parquet

| Źródło | Rewizja | Wiersze | Parquet | Bajty plików |
|---|---|---:|---:|---:|
| `JuDDGES/juddges-pl`, `pl-court/train` | `440826ddcca8e6a8d8999bd4c7711a6f98d270fc` | 437 450 | 9 | 11 281 806 208 |
| `JuDDGES/juddges-pl`, `pl-nsa/train` | ta sama | 2 254 392 | 46 | 31 801 408 337 |
| **Razem kanoniczny zbiór** | | **2 691 842** | **55** | **43 083 214 545** |
| starszy `JuDDGES/pl-court-raw-enriched`, `default/train` | `42b5d59239213add763bf24c785ce5f393819347` | 408 423 | 17 | 8 396 103 291 |

Kanoniczne pola: `judgment_id`, `docket_number`, `full_text`; stary zbiór ma `_id`, `signature`, `text`. Są to różne schematy. Pełny audyt kolumn ID wszystkich 72 plików wykazał 408 415 wspólnych identyfikatorów, 29 035 wyłącznie w nowym pl-court i **8 wyłącznie w raw**, bez pustych i zduplikowanych ID oraz bez kolizji z NSA. Pełna unia obejmuje **2 691 850 orzeczeń**. Dla wspólnych ID preferować nowszy rekord kanoniczny; nie twierdzić, że porównano ich pełną treść. Włączyć dokładnie osiem wskazanych rekordów raw z pięciu źródeł według `deploy/synology/evidence/id-audit.json`.

Każdy z 55 plików ma jeden duży row group (najczęściej 50 000 wierszy) bez indeksu stron `full_text`. Podział jobów na zakresy wierszy w oryginalnym pliku powodowałby wielokrotne odczyty tej samej dużej grupy. Dlatego pierwszy etap pobiera każdy plik raz i przepakowuje go do małych, bezpośrednio pobieranych assetów. Manifest źródeł: `deploy/synology/evidence/source-files.json`.

### Infrastruktura — publiczny stan zadania

**2026-12-01:** narzędzia zarządzania są dostępne, wykonano odczyt wymaganej konfiguracji i utworzono fork. Nie uruchomiono nowych usług na NAS. Prywatne identyfikatory kont, urządzeń, wolumenów, tunelu, domen i zasad dostępu pozostają poza repozytorium. Publiczne instrukcje używają parametrów przekazywanych przez operatora. Historia dostępności jest zwięźle zapisana w [publicznym checkpoint](deploy/synology/evidence/access-check-2026-11-30.md).

## 2. Docelowe połączenia

```mermaid
flowchart TD
  U["Przeglądarka"] --> F["Vercel: Next.js + SSR/API"]
  U --> E["Worker: /auth/v1, /rest/v1"]
  F --> E
  E --> A["Istniejący Access + Tunnel"]
  A --> N["Router HTTP w sieci cloudflared"]
  N --> B["FastAPI"]
  N --> R["PostgREST + GoTrue"]
  B --> P["PostgreSQL + halfvec(768)"]
  R --> P
  B --> M["Meilisearch"]
  B --> C["Redis + Celery solo"]
  B --> G["Vertex / Gemini"]
```

Worker ma stały allowlist originów i tras, usuwa dostarczone przez klienta nagłówki tożsamości/Service Token, wstrzykuje własny token tylko do ustalonego originu i nie podąża za przekierowaniami z poufnymi nagłówkami. Połączenie Vercel→backend zachowuje istniejący `BACKEND_API_KEY`. Publiczna ścieżka nie może sama zyskać tego klucza. `/auth/v1` i `/rest/v1` zachowują podpisane tokeny Supabase/RLS. Cache domyślnie wyłączony dla danych użytkownika; SSE przekazywane bez odczytu całego body. Nie obiecywać <2 ms CPU bez pomiaru.

COPY nie przechodzi przez Worker: osobny hostname Access TCP w istniejącym tunelu kieruje do PostgreSQL w prywatnej sieci Dockera. Runner uruchamia `cloudflared access tcp`, uwierzytelnia się Service Tokenem, łączy psycopg do portu loopback i wykonuje COPY binarne. Omija to limit body HTTP Cloudflare i nie wymaga endpointu administracyjnego FastAPI.

## 3. Rozmiary, modele i koszt

### Wektor i indeks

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

Bramka wolnego miejsca wymaga prognozowanego rozmiaru końcowego oraz 50%
zapasu roboczego. Prognozę tabel, indeksów i Meili trzeba wyznaczyć na podstawie
pilota i pełnych liczników; bez zmierzonego wolnego miejsca Load nie startuje.

Względem `vector(1536)` (6152 B) wartość jest około 4× mniejsza. Rzeczywisty
upstream przechowuje `vector(1024)` (4104 B), więc oszczędność samej wartości
wynosi 2,66×. Upstreamowy HNSW już używa `halfvec(1024)` (2056 B): zmiana na
768 zmniejsza jego część wektorową o około 25%, bez takiej gwarancji dla całego
grafu. Nie zakłada się, że cały indeks zmieści się w RAM.

### Model, pełny pomiar i koszt

Wybrano tymczasowy `text-multilingual-embedding-002`, natywne 768 wymiarów,
2048 tokenów na tekst, maks. pięć tekstów na predict. Model wycofywany jest
2027-04-01. Opcjonalny `gemini-embedding-001` używa 768 wymiarów MRL i jednej
treści na predict; wymaga oddzielnej kalkulacji oraz nowej przestrzeni wektorów.
RAG używa natywnego Gemini; model/region/IAM nadal wymagają sprawdzenia.
Domyślne `LLM_NAME` i `LLM_MINI_NAME` to `gemini-3.1-flash-lite`.
Embeddingi rozróżniają `RETRIEVAL_DOCUMENT` i `RETRIEVAL_QUERY`, wyłączają
automatyczne obcinanie tekstu i normalizują L2 przed FP16. Odrzucają NaN/Inf,
wektor zerowy oraz niezgodną liczbę odpowiedzi lub wymiar. Preflight odrzuca
wycofany model; innego modelu nie można podstawić bez nowego profilu.

Pełny census: **2 691 850 dokumentów**, **27 242 694 chunków**,
**2 719 jednostek**, **14 fal: 13 po 200 jednostek i ostatnia 119**,
**20 dokładnie pustych tekstów**.
Profil: `77517eafbcb3711f75ac17235fe4d76e7d8180e468845834f7e95b9ec54cbe51`. Wszystkie szczegóły i dowody:
[pełny raport korpusu](deploy/synology/evidence/corpus.md).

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

Cały zbiór w tym profilu Vertex przekracza skonfigurowany limit 270 USD.
Pełny płatny Map dla tego profilu pozostaje wyłączony. Publiczne ceny i pełne
liczniki są podstawą tego porównania; prywatne warunki finansowania operatora
nie są publikowane. Ten wynik nie ogranicza bezpłatnego wariantu CPU ani
osobnego pomiaru tańszych modeli.

**Zmiana overlapu nie domknie nawet hipotetycznej puli 500 USD dla tego modelu Vertex.** Z pełnego pokrycia tekstu wynika
dolna granica źródłowych znaków niebiałych:
`nonspace_input − (all_input_characters − source_text_characters)` =
**34 390 775 137**. Nawet przy zerowym overlapie i bez retry daje
to co najmniej **859,77 USD online** lub
**687,82 USD w provider batch**. To matematyczna granica
dolna, nie nowy dokładny pomiar źródłowych białych znaków. Różnica liczby
wszystkich znaków jest maksymalną liczbą niebiałych znaków dodanych przez
powtórzenia, więc można ją odjąć od wejściowego licznika niebiałych znaków.


### Tańszy wariant do pilota

W dokumentacji Google zidentyfikowano tańszego kandydata:
wbudowany BigQuery `embeddinggemma-2` — 768 wymiarów, 8192 tokenów i
0,02 USD / milion tokenów wejścia plus obliczenia BigQuery, bez opłat
Agent Platform. Wymaga osobnego liczenia tokenów, sprawdzenia kredytu,
eksportu, jakości i latencji oraz nowego adaptera i profilu. Nie wykonano
takiego pilota ani nie potwierdzono kosztu całkowitego poniżej 500 USD.
Przekroczenie budżetu obecnego profilu Vertex nie dowodzi nieopłacalności
każdej alternatywy Google. Szczegóły: [wariant BigQuery](deploy/synology/evidence/budget-alternative.md).


Źródła: [Google Free Program](https://docs.cloud.google.com/free/docs/free-cloud-features),
[cennik](https://cloud.google.com/model-garden/pricing),
[cykl życia modeli](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions),
[pgvector](https://github.com/pgvector/pgvector).

## 4. Deterministyczny pipeline danych

1. **Manifest źródeł:** przypiąć rewizje powyżej, ścieżkę, LFS SHA-256, rozmiar i liczbę wierszy wszystkich plików. Zachować oryginalne ID i dataset/config/split. UUID aplikacji wyprowadzać deterministycznie z namespace+źródła+pełnego ID; sygnatura pozostaje metadanymi.
2. **Prepare/census — bez płatnego API:** 55 jobów źródłowych i uzupełnienie ośmiu rekordów raw z pięciu wskazanych plików, maks. 20 równolegle. `hf_hub_download` przypiętego pliku, weryfikacja SHA-256, `pyarrow.iter_batches`, bez `streaming=True` od początku. Zachować wszystkie orzeczenia i pełną treść. Przepakować do release assetów z małymi row groups; domyślnie 1000 dokumentów na jednostkę i dodatkowy limit bajtów/chunków. Maksymalnie 1,5 GB/asset. Zakończenie jest ważne dopiero z manifestem checksum/liczników. Aggregate w jednym jobie, nie równoległe edytowanie wspólnego manifestu.
3. **Chunker utf8-boundary-v1, profil schema 2:** deterministyczne okna UTF-8 1800 B i overlap 160 B, bez rozcinania znaku; zachowane offsety źródłowe. Dokładnie pusty oryginalny tekst pozostaje dokumentem z metadanymi i zerem chunków. Nieprawidłowe typy, NUL i whitespace-only blokują źródło. Każda zmiana profilu ma inny hash.
4. **Kalibracja:** po pomyślnym census i bramce budżetu uruchomić trzy jednostki pilota (po jednej pl-court, pl-nsa i raw-only), zmierzyć dokumenty/chunki/sekundę oraz RPM/TPM. Cel 20–35 min/job jest kryterium doboru, nie gwarancją. Limit czasu 50 min, checkpoint po części paczki; rozmiar kolejnych jednostek ustala się z pomiaru. Pełny pomiar dał 2 719 jednostek, z uwzględnieniem granic plików i ograniczeń liczby chunków/bajtów.
5. **Map:** asynchroniczny Vertex REST, mały batch (legacy maks. 5 tekstów/request), globalnie podzielony budżet RPM między joby, exponential backoff z jitterem, `Retry-After`, skończona liczba prób, odrzucanie obcięć. Bez automatycznego rozrzucania między regionami/kontami, dopóki dostępność i rzeczywiste niezależne limity nie są potwierdzone.
6. **Release:** nazwa i konfiguracja zależą od rewizji, chunkera, modelu, wymiaru i źródła. Zapis Parquet/Zstd z embeddingiem FP16. Ponowienie sprawdza manifest i checksum już istniejącego wyniku; nie nadpisuje assetu o innej zawartości. Jeden manifest/marker per jednostka eliminuje race condition. Fale macierzy po 200; manifest wszystkich fal potrzebny przed Load.
7. **Begin Load:** nowy run_id i jeden advisory lock. Zapis rzeczywistych definicji indeksów HNSW/GIN oraz oryginalnych reloptions tylko tabel tego korpusu; usunięcie indeksów przed pierwszym COPY. Autovacuum jest wyłączane i przywracane wewnątrz transakcji każdej jednostki, więc przerwanie połączenia cofa również zmianę opcji, a między jobami nie pozostaje wyłączone. `synchronous_commit=off` wyłącznie w sesji loadera; potwierdzenia idempotentnych shardów nadal muszą pozwalać bezpiecznie odtworzyć utratę po crashu.
8. **Load:** jedna jednostka w transakcji, binarne COPY do tabel tymczasowych, walidacja liczników/modelu/SHA, merge po UUID/unikalnym source ID, commit rejestru załadowanych paczek. Meili ładować tekstowo/metadanymi, bez drugiego magazynu wektorów; czekać na sukces tasków, zapisywać ich stan i ponawiać bez duplikacji.
9. **Finalize:** po potwierdzeniu wszystkich jednostek, także Meili, uruchomić odłączony proces psql w istniejącym kontenerze PostgreSQL. Ten proces zachowuje wyłączny lock, ograniczony `maintenance_work_mem`, buduje HNSW `halfvec_cosine_ops`, odtwarza GIN i wykonuje `VACUUM ANALYZE` poza transakcją. Przeżywa koniec joba Actions; ukończone indeksy są checkpointami. Marker `maintenance_complete` nie udostępnia korpusu: końcowy loader ponownie sprawdza manifest, liczniki PostgreSQL/Meili i indeksy, a dopiero potem zapisuje trwałe `ready=true`. Odczyty końcowe mają wspólny limit czasu i są wznawialne. Nie uznawać bazy za gotową wyłącznie na podstawie liczby dokumentów.

## 5. Sekrety i wartości wdrożeniowe

| Miejsce | Nazwy / sposób pozyskania |
|---|---|
| GitHub | `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT`, `GCP_PROJECT_ID`, `GCP_LOCATION`; preferować OIDC. JSON service-account tylko gdy WIF rzeczywiście niedostępne. |
| GitHub, Load | `CF_ACCESS_CLIENT_ID`, `CF_ACCESS_CLIENT_SECRET`, `CF_DB_HOSTNAME`, `CORPUS_DATABASE_PASSWORD`; jawne host/port/nazwa bazy w Variables. |
| GitHub, deployment | `PORTAINER_URL`, `PORTAINER_API_KEY`, endpoint/stack ID; `CLOUDFLARE_API_TOKEN`, account ID; `VERCEL_TOKEN`, org/project ID. Nie są obecnie odczytane. |
| NAS | `POSTGRES_PASSWORD`, `JWT_SECRET`, wygenerowane podpisane `SUPABASE_ANON_KEY`/`SUPABASE_SERVICE_ROLE_KEY`, `BACKEND_API_KEY`, `REDIS_AUTH`, `MEILI_MASTER_KEY`; powstałe lokalnie losowo po odzyskaniu dostępu. |
| NAS, Vertex | ADC przez dedykowaną tożsamość/projekt; plik credential jako secret mount, nie warstwa obrazu. |
| Vercel | publiczny URL Supabase/anon key, publiczny URL API/site, serwerowy `API_BASE_URL`, `BACKEND_API_KEY`, opcjonalnie Resend/Sentry. Nigdy service role/DB/Vertex do `NEXT_PUBLIC_*`. |
| Worker | origin tunelu, allowlist originów, Service Token, sekret do bramkowania ruchu serwerowego; zero sekretów w wrangler vars lub publicznym bundlu. |

Nie wymagać od użytkownika sekretu, który można wygenerować albo odczytać przez już uprawnione narzędzia. Nie odczytywać ani zmieniać Vaultwarden w celu tego wdrożenia.

## 6. Zadania implementacji i checklisty

### Task 1: Wspólny provider Vertex i natywny Gemini RAG

**Files:** `backend/app/embedding_providers.py`, `backend/app/services/meilisearch_embeddings.py`, `backend/packages/juddges_search/juddges_search/{embeddings,llms,llm_provider}.py`, nowy moduł providerów, walidacja konfiguracji, zależności/lockfile; odpowiadające testy backendu.

**Interfaces:** wspólne `embed_documents(list[str])` i `embed_query(str)` zwracają poprawne wektory 768; `EMBEDDING_PROVIDER=vertex`, `EMBEDDING_MODEL=text-multilingual-embedding-002`, `EMBEDDING_DIMENSION=768`; `LLM_PROVIDER=vertex` uruchamia natywny factory Gemini. Domyślny dotychczasowy tryb zachować dla upstreamowych testów.

- [x] Napisać i zobaczyć niepowodzenie testów dla task type, wymiaru, normalizacji, NaN, truncated response, retry i braku klucza OpenAI w trybie Vertex.
- [x] Zaimplementować provider oraz podłączyć wszystkie ścieżki wyszukiwania/RAG bez lokalnego modelu na NAS.
- [x] Zaktualizować i sprawdzić lockfile oraz uruchomić testy zmienionych modułów i powiązanych ścieżek upstreamu; po integracji 379 testów backendu przeszło.
- [ ] Uzyskać zielony wynik całego upstreamowego suite. Dwie szerokie próby nie zakończyły się; nie są zaliczonymi testami.
- [x] Osobny przegląd zmian i zapis wyniku w CHANGELOG.

### Task 2: Census, jednostki Map i trwałe wznowienie w Releases

**Files:** nowy `scripts/corpus/` (manifest, prepare, chunker, vertex client, map/release, CLI), `scripts/corpus/requirements.txt`, testy `scripts/corpus/tests/`, `.github/workflows/shard-vectorize-release.yml`.

**Interfaces:** przypięty manifest źródeł w evidence; wersjonowany JSON konfiguracji i jego SHA-256; wynik Parquet z pełnym ID i UUID, dokumentami/chunkami/offsetami/FP16, kompletna specyfikacja kolumn udokumentowana przy CLI. Tryb `census` nie potrzebuje sekretu GCP. Tryb `vectorize` wymaga raportu census oraz pozytywnego budget gate.

- [x] Testy najpierw: Unicode/overlap/pełne pokrycie tekstu, źródła z slash-ID, mapy >256 pozycji, duplikat/kolidujący checksum, budget limit i wznowienie.
- [x] Zaimplementować source-once prepare i rzeczywiste liczniki; żadnych przykładowych wyników przedstawianych jako pomiar korpusu.
- [x] Zaimplementować Map z ograniczeniem RPM, zamkniętym budżetem, walidacją response i checkpointami/immutable assets.
- [x] Workflow ma rozdzielone fazy bezpłatne/płatne i nie startuje na pushu; pełny bieg dopiero po zapisanym wyniku pilota.
- [x] Zweryfikować CLI na syntetycznym Parquet i rzeczywistych źródłach bez płatnego API oraz przejrzeć kontrakt z loaderem; 37 testów corpus przeszło, w tym odzyskanie po planowym cutoff.

### Task 3: Schemat 768, pełny silnik PostgreSQL i bulk loader

**Files:** nowa migracja `supabase/migrations/20261130000001_synology_halfvec768.sql`, `backend/app/search_v2/pg_engine.py`, adapter wyboru w `api.py`, `scripts/corpus/load.py`, `scripts/corpus/finalize.py`, `.github/workflows/bulk-load-synology.yml`; testy SQL/backend/loader.

**Interfaces:** `FULL_CORPUS_BACKEND=pgvector` zachowuje istniejący response `/search/v2`; oryginalny `judgment_id` i pola dokumentu nie zmieniają znaczenia. Podpisy RPC używane przez PostgREST pozostają kompatybilne (query vector jest rzutowany do halfvec). Loader konsumuje dokładnie format Task 2 i przechowuje stan run/part/checksum.

- [x] Testy najpierw: odczyt NSA `/doc/...`, filtry dat/sądu, 768 query i użycie indeksu, duplikaty/rollback oraz odmowa konwersji istniejącego, niezgodnego modelu.
- [x] Zastosować fizyczne halfvec do obu tabel i powiązanych funkcji oraz kolumn reasoning_lines, bez cichego skracania istniejących wektorów.
- [x] Zaimplementować engine pełnego korpusu oraz pełny tekst; nie kierować wszystkich użytkowników do niekompletnego curated jako obejścia.
- [x] Zaimplementować binarne COPY, ledger paczek, przywracanie autovacuum i finalizację po sprawdzeniu kompletności Meili.
- [x] Uruchomić lokalne testy oraz testy z rzeczywistym throwaway PostgreSQL; połączone 49 testów migracji/RAG/loadera i gateway przeszło na PostgreSQL 16.16 / pgvector 0.8.2 / nginx 1.28.0.

### Task 4: Odtwarzalny stos, edge i workflow budowania

**Files:** `deploy/synology/{compose.yaml,.env.example,README.md,sql/,nginx.conf}`, Bookworm Dockerfiles, `deploy/edge/`, `.github/workflows/build-push-deploy.yml`, instrukcja Vercel/Pages i skrypt preflight.

**Interfaces:** osiem stałych usług `juddges-postgres`, `postgrest`, `auth`, `juddges-gateway`, `meilisearch`, `backend`, `worker`, `redis` oraz kończący pracę migrator. Usługi podłączone do istniejącej zewnętrznej sieci mają unikalne nazwy; aliasy `postgres`/`gateway` pozostają wyłącznie prywatne. Backend/worker używają tego samego obrazu `ghcr.io/elconcept/juddges-backend:<sha>@<digest>`. Nazwa zewnętrznej sieci pochodzi z rzeczywistego inventory przed wdrożeniem. Konfiguracja wymaga nieznanych jeszcze domen/path, zamiast wstawiać wymyślone wartości.

- [x] Lokalnie zweryfikować Compose, kolejność auth→migrations→PostgREST/backend, niezmienny obraz, brak build na NAS, limity i prawdziwy JWT/RLS.
- [x] Worker testy routingu, originów, odcięcia podrobionych nagłówków, braku sekretu w redirect i streamingu SSE bez buforowania; 6 testów przeszło.
- [x] Przygotować Actions budujące amd64, sprawdzające Bookworm i zawartość helperów, testujące obrazy i publikujące GHCR przed aktualizacją konkretnego stacka.
- [ ] Uruchomić ten workflow w GitHub i uzyskać rzeczywiste receipts/test całego stosu Docker; lokalny runtime nie ma demona Docker.
- [x] Przygotować skrypt host preflight tworzący wyłącznie nowe puste katalogi, sprawdzający filesystem/+C i dostępność RAM/dysku; 13 testów infrastruktury przeszło.
- [x] Dodać deterministyczne migracje/routing auth+rest, konfigurację Vercel oraz Pages statusu ingestu; produkcyjny build Next.js przeszedł.
- [ ] Uruchomić 63 przeglądarkowe kontrakty frontendu; pobranie wymaganego Chromium zwraca HTTP 403 w bieżącym runtime.

### Task 5: Wdrożenie, smoke test, pełny bieg

- [x] Odczytać specyfikację, sklonować upstream, przypiąć commit, wykonać rekonesans kodu i metadanych HF.
- [x] Spróbować rekonesansu portalu; zapisać rzeczywisty błąd i uruchomić ponowne uwierzytelnienie.
- [x] Zapisać ten plan przed implementacją.
- [x] Sprawdzić dostęp Cloud Infrastructure oraz odczytać metadane projektów GCP, billingu, API i wybranych quota; saldo i kwalifikacja kredytu pozostają niepotwierdzone.
- [x] Odczytać inventory i ustalić istniejący tunel/sieć. Dostępne zasoby są granicą ochronną; nie przydzielać ich automatycznie JuDDGES.
- [x] Utworzyć publiczny fork `elconcept/juddges-app` oraz gałąź wdrożeniową od przypiętego commitu bazowego.
- [ ] Opublikować plan i kod, skonfigurować potrzebne Secrets/Variables oraz tożsamości GCP/CF/Vercel bez ujawniania wartości.
- [x] Wykonać pełny audyt ID raw-vs-canonical wszystkich 72 plików: 2 691 850 unikalnych orzeczeń, w tym osiem raw-only.
- [x] Zakończyć pełny nieodpłatny census: 60/60 źródeł, 2 691 850 dokumentów, 27 242 694 chunków i 2 719 jednostek; niezależny audyt sum/provenance zakończony.
- [ ] Opublikować przygotowane assety i właściwy census Releases po uzyskaniu dostępu do forka; lokalny pomiar nie jest opublikowanym katalogiem ani uprawnieniem do Map.
- [ ] Przygotować katalogi na NAS z +C, sprawdzić obrazy na kernelu DSM, uruchomić lekki stos, migracje i gateway.
- [ ] Dopisać nowe hostname/routing/Access/Worker, zachowując istniejące usługi. Wdrożyć Vercel i docs/status Pages.
- [ ] Potwierdzić uprawnienie kredytu i limity projektu; uruchomić pilot trzech jednostek HF→Map→Release→COPY→Meili→finalizacja→UI/RAG.
- [ ] Sprawdzić count/checksum/ID/full text, wyszukiwanie polskie, odpowiedź z cytowanymi fragmentami i SSE. Zmierzyć CPU/RAM/IOPS oraz miejsce, poprawić parametry paczki.
- [ ] Jeżeli pilot i budżet są pozytywne, uruchomić pełną macierz oraz kontrolowany loader. Jeśli budżet nie wystarcza, zachować wszystkie wyniki census/pilota i blokadę pełnego płatnego biegu; nie uruchamiać tylko części korpusu pod nazwą „pełny”.
- [ ] Po pełnej finalizacji oznaczyć gotowość, zapisać dokładne liczniki i URL działającego UI oraz zużycie kredytu.

## 7. Stan wykonania i zasady aktualizacji

Każdy etap kończy się wpisem do `CHANGELOG.md` z rzeczywistym wynikiem testów i skutków zewnętrznych. Zmiana decyzji musi mieć powód i koszt. Brak dostępu, sekretów albo przekroczenie budżetu pozostają widocznymi blokadami, nie „zaliczonymi” krokami. Kod, lokalny test i faktyczne wdrożenie są trzema różnymi wynikami.

Aktualny stan jest podany na początku planu. Historyczne wyniki i ograniczenia pozostają w CHANGELOG oraz raportach weryfikacji; statusu wcześniejszego checkpointu nie należy traktować jako bieżącego.
