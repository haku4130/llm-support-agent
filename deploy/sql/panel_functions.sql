-- Read-only support access to the panel DB. Safe to re-run: CREATE OR REPLACE, no DDL on panel tables.
-- Run as a superuser in the panel database. Roles are created without passwords; set the support_agent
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
REVOKE ALL ON public.users, public.connection_activity, public.devices,
    public.subscription_fetches, public.places, public.nodes, public.location_groups,
    public.location_group_items FROM support_agent_owner;
GRANT SELECT (id, link_id) ON public.users TO support_agent_owner;
GRANT SELECT (id, online_at, first_seen_at, last_node_id)
    ON public.connection_activity TO support_agent_owner;
GRANT SELECT (user_id, platform, os_version, device_model, created_at, updated_at)
    ON public.devices TO support_agent_owner;
GRANT SELECT (user_id, user_agent, config_format, request_at)
    ON public.subscription_fetches TO support_agent_owner;
GRANT SELECT (uuid, label, disabled, hidden, sort_order)
    ON public.places TO support_agent_owner;
GRANT SELECT (uuid, name) ON public.location_groups TO support_agent_owner;
GRANT SELECT (group_id, location_id) ON public.location_group_items TO support_agent_owner;
GRANT SELECT (uuid, name, country_code, online, disabled, changed_at)
    ON public.nodes TO support_agent_owner;

CREATE OR REPLACE FUNCTION support_agent.subscription_devices(p_link_id text)
RETURNS TABLE (
    platform text, os_version text, device_model text, created_at timestamp,
    updated_at timestamp
)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT d.platform::text, d.os_version::text, d.device_model::text, d.created_at::timestamp,
           d.updated_at::timestamp
    FROM public.users u
    JOIN public.devices d ON d.user_id = u.id
    WHERE u.link_id = p_link_id
    ORDER BY d.created_at NULLS LAST;
END
$$;

CREATE OR REPLACE FUNCTION support_agent.subscription_requests(p_link_id text, p_limit integer)
RETURNS TABLE (request_at timestamp, user_agent text, config_format text)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT h.request_at::timestamp, h.user_agent::text, h.config_format::text
    FROM public.users u
    JOIN public.subscription_fetches h ON h.user_id = u.id
    WHERE u.link_id = p_link_id
    ORDER BY h.request_at DESC NULLS LAST
    LIMIT LEAST(GREATEST(COALESCE(p_limit, 0), 0), 50);
END
$$;

CREATE OR REPLACE FUNCTION support_agent.subscription_activity(p_link_id text)
RETURNS TABLE (online_at timestamp, first_seen_at timestamp, node_name text)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT t.online_at::timestamp, t.first_seen_at::timestamp, n.name::text
    FROM public.users u
    JOIN public.connection_activity t ON t.id = u.id
    LEFT JOIN public.nodes n ON n.uuid = t.last_node_id
    WHERE u.link_id = p_link_id;
END
$$;

CREATE OR REPLACE FUNCTION support_agent.locations()
RETURNS TABLE (label text, disabled boolean, hidden boolean)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    -- Only locations in the default group are offered to customers.
    SELECT h.label::text, h.disabled, h.hidden
    FROM public.places h
    JOIN public.location_group_items m ON m.location_id = h.uuid
    JOIN public.location_groups g ON g.uuid = m.group_id AND g.name = 'default'
    ORDER BY h.sort_order, h.label;
END
$$;

CREATE OR REPLACE FUNCTION support_agent.nodes_status()
RETURNS TABLE (
    name text, country_code text, online boolean, disabled boolean,
    changed_at timestamp
)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    RETURN QUERY
    SELECT n.name::text, n.country_code::text, n.online, n.disabled,
           n.changed_at::timestamp
    FROM public.nodes n
    ORDER BY n.name;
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
