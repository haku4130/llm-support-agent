-- A made-up panel schema: only the tables the functions read, plus secrets they must not reach.
create table users (
    id bigserial primary key,
    link_id text not null unique,
    secret_key uuid not null default gen_random_uuid()
);

create table node_configs (uuid uuid primary key default gen_random_uuid(), name text not null);
create view v_control as select * from node_configs;

create table nodes (
    uuid uuid primary key default gen_random_uuid(),
    name text not null unique,
    country_code text not null default 'XX',
    online boolean not null default false,
    disabled boolean not null default false,
    changed_at timestamp(3)
);

create table connection_activity (
    id bigint primary key references users (id),
    online_at timestamp(3),
    first_seen_at timestamp(3),
    last_node_id uuid references nodes (uuid)
);

create table devices (
    device_key varchar(64) not null,
    user_id bigint not null references users (id),
    platform text,
    os_version text,
    device_model text,
    request_ip text,
    created_at timestamp(3) not null default now(),
    updated_at timestamp(3) not null default now(),
    primary key (device_key, user_id)
);

create table subscription_fetches (
    id bigserial primary key,
    user_id bigint not null references users (id),
    request_ip text,
    user_agent text,
    config_format text not null default 'UNKNOWN',
    request_at timestamp(3) not null default now()
);

create table places (
    uuid uuid primary key default gen_random_uuid(),
    sort_order serial,
    label varchar(100) not null,
    disabled boolean not null default false,
    hidden boolean not null default false
);

create table location_groups (
    uuid uuid primary key default gen_random_uuid(),
    name varchar(100) not null unique
);

create table location_group_items (
    group_id uuid not null references location_groups (uuid),
    location_id uuid not null references places (uuid),
    primary key (group_id, location_id)
);

insert into users (id, link_id) values (1, 'abc'), (2, 'xyz');

insert into nodes (uuid, name, country_code, online, disabled, changed_at) values
    ('00000000-0000-0000-0000-000000000001', 'node-a', 'PT', true, false, '2026-11-01 10:00'),
    ('00000000-0000-0000-0000-000000000002', 'node-b', 'IS', false, true, '2026-11-02 10:00');

insert into connection_activity values
    (1, '2026-11-05 12:00', '2026-01-02 08:00', '00000000-0000-0000-0000-000000000001'),
    (2, null, null, null);

insert into devices (device_key, user_id, platform, os_version, device_model, request_ip, created_at, updated_at) values
    ('dev-alice-1', 1, 'ios', '18.1', 'iPhone 15', '203.0.113.7', '2026-03-01 10:00', '2026-11-01 10:00'),
    ('dev-bob-1', 2, 'android', '14', 'Pixel 8', '203.0.113.9', '2026-04-01 10:00', '2026-11-02 10:00');

insert into subscription_fetches (user_id, request_ip, user_agent, config_format, request_at)
select 1, '203.0.113.7', 'AcmeApp/1.0', 'JSON',
       '2026-10-01 00:00'::timestamp + g * interval '1 minute'
from generate_series(1, 60) g;
insert into subscription_fetches (user_id, request_ip, user_agent, config_format, request_at)
values (2, '203.0.113.9', 'BobAgent/2', 'YAML', '2026-10-02 00:00');

insert into location_groups (uuid, name) values
    ('00000000-0000-0000-0000-0000000000a1', 'default'),
    ('00000000-0000-0000-0000-0000000000a2', 'other');
insert into places (uuid, label, disabled, hidden) values
    ('00000000-0000-0000-0000-0000000000c1', 'PT fast', false, false),
    ('00000000-0000-0000-0000-0000000000c2', 'IS old', true, false),
    ('00000000-0000-0000-0000-0000000000c3', 'Hidden', false, true),
    ('00000000-0000-0000-0000-0000000000c4', 'Other group', false, false),
    ('00000000-0000-0000-0000-0000000000c5', 'No group', false, false);
insert into location_group_items values
    ('00000000-0000-0000-0000-0000000000a1', '00000000-0000-0000-0000-0000000000c1'),
    ('00000000-0000-0000-0000-0000000000a1', '00000000-0000-0000-0000-0000000000c2'),
    ('00000000-0000-0000-0000-0000000000a1', '00000000-0000-0000-0000-0000000000c3'),
    ('00000000-0000-0000-0000-0000000000a2', '00000000-0000-0000-0000-0000000000c1'),
    ('00000000-0000-0000-0000-0000000000a2', '00000000-0000-0000-0000-0000000000c4');
