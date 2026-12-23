create table users (
    id integer primary key,
    telegram_id bigint,
    username varchar(255),
    email varchar(255),
    password_hash varchar(255),
    status varchar(20),
    balance_minor integer,
    created_at timestamptz
);

create table tariffs (
    id integer primary key,
    name varchar(255) not null,
    is_active boolean not null,
    device_limit integer not null,
    extra_device_minor integer,
    device_limit_max integer,
    prices_by_days json not null
);

create table subscriptions (
    id integer primary key,
    user_id integer not null references users (id),
    status varchar(20),
    is_trial boolean,
    end_date timestamptz not null,
    device_limit integer,
    link_id varchar(255),
    tariff_id integer references tariffs (id)
);

create table transactions (
    id integer primary key,
    user_id integer not null references users (id),
    type varchar(50) not null,
    amount_minor integer not null,
    payment_method varchar(50),
    completed boolean,
    created_at timestamptz
);

create table service_settings (
    id integer primary key,
    key varchar(255) not null unique,
    value text
);

create unique index ix_users_telegram_id on users (telegram_id);

create table promocodes (id integer primary key, code text not null);
create view v_control as select * from promocodes;

insert into promocodes values (1, 'SECRET10');

insert into users values
    (1, 111, 'alice', 'alice@example.com', 'hash-a', 'active', 15000, '2026-01-01 10:00+00'),
    (2, 222, 'bob', 'bob@example.com', 'hash-b', 'active', 700, '2026-02-01 10:00+00');

insert into tariffs values
    (1, 'Basic', true, 3, 5000, 10, '{"30": 30000, "90": 80000}'),
    (2, 'Pro', true, 5, 7000, 15, '{"30": 29900}'),
    (3, 'Legacy', false, 2, null, null, '{"30": 9900}');

insert into subscriptions values
    (1, 1, 'active', false, '2026-12-01 00:00+00', 3, 'abc', 1),
    (2, 1, 'expired', true, '2026-03-01 00:00+00', 1, 'abd', null),
    (3, 2, 'active', false, '2026-11-20 00:00+00', 5, 'xyz', 2);

insert into transactions values
    (1, 1, 'TOPUP', 10000, 'card', true, '2026-05-01 10:00+00'),
    (2, 1, 'PURCHASE', -5000, null, true, '2026-06-01 10:00+00'),
    (3, 2, 'TOPUP', 99900, 'wallet', true, '2026-06-02 10:00+00');
insert into transactions
select 100 + g, 1, 'TOPUP', 100, 'card', true,
       '2026-07-01 00:00+00'::timestamptz + g * interval '1 hour'
from generate_series(1, 30) g;

insert into service_settings values (1, 'trial_days', '3'), (2, 'OTHER', 'x');
