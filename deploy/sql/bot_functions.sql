-- Read-only support access to the bot DB. Safe to re-run: CREATE OR REPLACE, no DDL on bot tables.
-- Run as a superuser in the bot database. Roles are created without passwords; set the support_agent
-- password separately. One transaction: a failure leaves the previous state untouched.
BEGIN;

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'support_agent_owner') THEN
        CREATE ROLE support_agent_owner NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'support_agent') THEN
        CREATE ROLE support_agent LOGIN;
    END IF;
END
$$;

ALTER ROLE support_agent SET default_transaction_read_only = on;
ALTER ROLE support_agent SET statement_timeout = '5s';
ALTER ROLE support_agent CONNECTION LIMIT 5;

CREATE SCHEMA IF NOT EXISTS support_agent AUTHORIZATION support_agent_owner;
REVOKE ALL ON SCHEMA support_agent FROM PUBLIC;
GRANT USAGE ON SCHEMA support_agent TO support_agent;

-- Column-level grants: the table-level revoke also clears any wider grant.
REVOKE ALL ON public.users, public.subscriptions, public.tariffs, public.transactions,
    public.service_settings FROM support_agent_owner;
GRANT SELECT (id, telegram_id, status, balance_minor, created_at)
    ON public.users TO support_agent_owner;
GRANT SELECT (user_id, status, is_trial, end_date, device_limit, link_id, tariff_id)
    ON public.subscriptions TO support_agent_owner;
GRANT SELECT (id, name, is_active, device_limit, extra_device_minor, device_limit_max,
    prices_by_days) ON public.tariffs TO support_agent_owner;
GRANT SELECT (user_id, type, amount_minor, completed, payment_method, created_at)
    ON public.transactions TO support_agent_owner;
GRANT SELECT (key, value) ON public.service_settings TO support_agent_owner;

CREATE OR REPLACE FUNCTION support_agent.customer_by_telegram(p_telegram_id bigint)
RETURNS TABLE (user_id integer, status text, balance_minor integer, created_at timestamptz)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT u.id, u.status::text, u.balance_minor, u.created_at
    FROM public.users u
    WHERE u.telegram_id = p_telegram_id
    ORDER BY u.id;
END
$$;

CREATE OR REPLACE FUNCTION support_agent.customer_by_link_id(p_link_id text)
RETURNS TABLE (user_id integer, status text, balance_minor integer, created_at timestamptz)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT u.id, u.status::text, u.balance_minor, u.created_at
    FROM public.users u
    WHERE u.id IN (
        SELECT s.user_id FROM public.subscriptions s WHERE s.link_id = p_link_id
    )
    ORDER BY u.id;
END
$$;

CREATE OR REPLACE FUNCTION support_agent.customer_subscriptions(p_telegram_id bigint)
RETURNS TABLE (
    status text, is_trial boolean, end_date timestamptz, device_limit integer,
    tariff_name text, link_id text
)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT s.status::text, s.is_trial, s.end_date, s.device_limit,
           t.name::text, s.link_id::text
    FROM public.users u
    JOIN public.subscriptions s ON s.user_id = u.id
    LEFT JOIN public.tariffs t ON t.id = s.tariff_id
    WHERE u.telegram_id = p_telegram_id
    ORDER BY s.end_date DESC NULLS LAST;
END
$$;

CREATE OR REPLACE FUNCTION support_agent.customer_subscription_by_link_id(p_link_id text)
RETURNS TABLE (
    status text, is_trial boolean, end_date timestamptz, device_limit integer,
    tariff_name text, link_id text
)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT s.status::text, s.is_trial, s.end_date, s.device_limit,
           t.name::text, s.link_id::text
    FROM public.subscriptions s
    LEFT JOIN public.tariffs t ON t.id = s.tariff_id
    WHERE s.link_id = p_link_id
    ORDER BY s.end_date DESC NULLS LAST;
END
$$;

CREATE OR REPLACE FUNCTION support_agent.customer_transactions(p_telegram_id bigint, p_limit integer)
RETURNS TABLE (
    type text, amount_minor integer, completed boolean, payment_method text,
    created_at timestamptz
)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT x.type::text, x.amount_minor, x.completed, x.payment_method::text, x.created_at
    FROM public.users u
    JOIN public.transactions x ON x.user_id = u.id
    WHERE u.telegram_id = p_telegram_id
    ORDER BY x.created_at DESC NULLS LAST
    LIMIT LEAST(GREATEST(COALESCE(p_limit, 0), 0), 20);
END
$$;

CREATE OR REPLACE FUNCTION support_agent.active_tariffs()
RETURNS TABLE (
    name text, device_limit integer, extra_device_minor integer, device_limit_max integer,
    prices_by_days json
)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT t.name::text, t.device_limit, t.extra_device_minor, t.device_limit_max, t.prices_by_days
    FROM public.tariffs t
    WHERE t.is_active
    ORDER BY t.id;
END
$$;

CREATE OR REPLACE FUNCTION support_agent.trial_days()
RETURNS integer
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN (
        SELECT NULLIF(btrim(s.value), '')::integer
        FROM public.service_settings s
        WHERE s.key = 'trial_days'
    );
END
$$;

DO $$
DECLARE
    f record;
BEGIN
    FOR f IN
        SELECT p.oid::regprocedure AS sig
        FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
        WHERE n.nspname = 'support_agent'
    LOOP
        EXECUTE format('ALTER FUNCTION %s OWNER TO support_agent_owner', f.sig);
        EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC', f.sig);
        EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO support_agent', f.sig);
    END LOOP;
END
$$;

COMMIT;
