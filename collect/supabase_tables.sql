-- Online collection for the pilot survey and the labelling form (run once in the Supabase SQL editor).
-- The public (anon) role may only INSERT. It cannot read, change or delete anything.
-- Only the service_role key, which stays on your own machine, can read the rows.

create table if not exists public.pilot_responses (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  response_id text not null unique check (char_length(response_id) between 8 and 64),
  payload jsonb not null check (pg_column_size(payload) < 20000 and (payload->>'consent') = 'true')
);

create table if not exists public.label_responses (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  response_id text not null unique check (char_length(response_id) between 8 and 64),
  payload jsonb not null check (pg_column_size(payload) < 20000 and jsonb_typeof(payload->'labels') = 'object')
);

create table if not exists public.demo_events (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  kind text,
  visitor text,
  role_bucket text,
  score integer,
  verdict text,
  cached boolean,
  borderline boolean,
  masked boolean,
  rating text,
  reason text
);

alter table public.pilot_responses enable row level security;
alter table public.label_responses enable row level security;
alter table public.demo_events enable row level security;

revoke all on public.pilot_responses from anon, authenticated;
revoke all on public.label_responses from anon, authenticated;
revoke all on public.demo_events from anon, authenticated;
grant insert on public.pilot_responses to anon;
grant insert on public.label_responses to anon;
grant insert on public.demo_events to anon;

drop policy if exists "anon can insert" on public.pilot_responses;
create policy "anon can insert" on public.pilot_responses for insert to anon with check (true);

drop policy if exists "anon can insert" on public.label_responses;
create policy "anon can insert" on public.label_responses for insert to anon with check (true);

drop policy if exists "anon can insert" on public.demo_events;
create policy "anon can insert" on public.demo_events for insert to anon with check (true);
