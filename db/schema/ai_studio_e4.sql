--
-- PostgreSQL database dump
--

\restrict ShIfkOc8k54IJtKxtQIoeCN9h4aIJ9LiFExOF9VPCEFhTbrhA0D5qXwYRhByoBa

-- Dumped from database version 16.16
-- Dumped by pg_dump version 16.16

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: e4_approvals; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.e4_approvals (
    id character varying(64) NOT NULL,
    data json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: e4_executions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.e4_executions (
    id character varying(64) NOT NULL,
    data json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: e4_exports; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.e4_exports (
    id character varying(64) NOT NULL,
    data json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: e4_idempotency_keys; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.e4_idempotency_keys (
    id character varying(64) NOT NULL,
    data json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: e4_promotions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.e4_promotions (
    id character varying(64) NOT NULL,
    data json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: e4_workflow_versions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.e4_workflow_versions (
    id character varying(64) NOT NULL,
    data json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: e4_workflows; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.e4_workflows (
    id character varying(64) NOT NULL,
    data json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: workflow_executions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.workflow_executions (
    id character varying(64) NOT NULL,
    workflow_id character varying(64) NOT NULL,
    status character varying(32),
    trigger_type character varying(32),
    current_node character varying(64),
    logs_json json,
    started_at timestamp without time zone,
    finished_at timestamp without time zone
);


--
-- Name: workflows; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.workflows (
    id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    name character varying(255) NOT NULL,
    version integer,
    status character varying(32),
    graph_json json NOT NULL,
    canonical_hash character varying(64) NOT NULL,
    created_at timestamp without time zone,
    updated_at timestamp without time zone
);


--
-- Name: e4_approvals e4_approvals_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.e4_approvals
    ADD CONSTRAINT e4_approvals_pkey PRIMARY KEY (id);


--
-- Name: e4_executions e4_executions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.e4_executions
    ADD CONSTRAINT e4_executions_pkey PRIMARY KEY (id);


--
-- Name: e4_exports e4_exports_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.e4_exports
    ADD CONSTRAINT e4_exports_pkey PRIMARY KEY (id);


--
-- Name: e4_idempotency_keys e4_idempotency_keys_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.e4_idempotency_keys
    ADD CONSTRAINT e4_idempotency_keys_pkey PRIMARY KEY (id);


--
-- Name: e4_promotions e4_promotions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.e4_promotions
    ADD CONSTRAINT e4_promotions_pkey PRIMARY KEY (id);


--
-- Name: e4_workflow_versions e4_workflow_versions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.e4_workflow_versions
    ADD CONSTRAINT e4_workflow_versions_pkey PRIMARY KEY (id);


--
-- Name: e4_workflows e4_workflows_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.e4_workflows
    ADD CONSTRAINT e4_workflows_pkey PRIMARY KEY (id);


--
-- Name: workflow_executions workflow_executions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.workflow_executions
    ADD CONSTRAINT workflow_executions_pkey PRIMARY KEY (id);


--
-- Name: workflows workflows_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.workflows
    ADD CONSTRAINT workflows_pkey PRIMARY KEY (id);


--
-- Name: ix_e4_approvals_created_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_e4_approvals_created_at ON public.e4_approvals USING btree (created_at);


--
-- Name: ix_e4_executions_created_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_e4_executions_created_at ON public.e4_executions USING btree (created_at);


--
-- Name: ix_e4_exports_created_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_e4_exports_created_at ON public.e4_exports USING btree (created_at);


--
-- Name: ix_e4_idempotency_keys_created_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_e4_idempotency_keys_created_at ON public.e4_idempotency_keys USING btree (created_at);


--
-- Name: ix_e4_promotions_created_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_e4_promotions_created_at ON public.e4_promotions USING btree (created_at);


--
-- Name: ix_e4_workflow_versions_created_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_e4_workflow_versions_created_at ON public.e4_workflow_versions USING btree (created_at);


--
-- Name: ix_e4_workflows_created_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_e4_workflows_created_at ON public.e4_workflows USING btree (created_at);


--
-- Name: ix_workflow_executions_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_workflow_executions_id ON public.workflow_executions USING btree (id);


--
-- Name: ix_workflow_executions_workflow_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_workflow_executions_workflow_id ON public.workflow_executions USING btree (workflow_id);


--
-- Name: ix_workflows_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_workflows_id ON public.workflows USING btree (id);


--
-- Name: ix_workflows_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_workflows_project_id ON public.workflows USING btree (project_id);


--
-- Name: workflow_executions workflow_executions_workflow_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.workflow_executions
    ADD CONSTRAINT workflow_executions_workflow_id_fkey FOREIGN KEY (workflow_id) REFERENCES public.workflows(id);


--
-- PostgreSQL database dump complete
--

\unrestrict ShIfkOc8k54IJtKxtQIoeCN9h4aIJ9LiFExOF9VPCEFhTbrhA0D5qXwYRhByoBa

