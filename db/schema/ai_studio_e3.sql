--
-- PostgreSQL database dump
--

\restrict dL9a8aYo7nanxuHEouH4nSOYFJdDv8KoNrzAb57xgD8JZ8hHRcoJr3as7PewAGg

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
-- Name: audit_events; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.audit_events (
    id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    actor_type character varying(16) NOT NULL,
    actor_id character varying(128) NOT NULL,
    ts timestamp without time zone NOT NULL,
    action character varying(64) NOT NULL,
    resource_ref character varying(255),
    outcome character varying(16) NOT NULL,
    reason text,
    approval_id character varying(64),
    request_id character varying(64) NOT NULL
);


--
-- Name: conversations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.conversations (
    id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    title character varying(255) NOT NULL,
    created_at timestamp without time zone,
    user_email character varying(255)
);


--
-- Name: knowledge_embeddings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.knowledge_embeddings (
    chunk_id character varying(128) NOT NULL,
    source_table character varying(32) NOT NULL,
    source_id character varying(64) NOT NULL,
    chunk_index integer NOT NULL,
    name character varying(255) NOT NULL,
    category character varying(128),
    text text NOT NULL,
    content_hash character varying(64) NOT NULL,
    source_updated_at timestamp without time zone,
    vector json NOT NULL,
    model character varying(64) NOT NULL,
    indexed_at timestamp without time zone
);


--
-- Name: message_embeddings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.message_embeddings (
    message_id character varying(64) NOT NULL,
    conversation_id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    user_email character varying(255),
    role character varying(32) NOT NULL,
    text text NOT NULL,
    vector json NOT NULL,
    model character varying(64) NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: messages; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.messages (
    id character varying(64) NOT NULL,
    conversation_id character varying(64) NOT NULL,
    role character varying(32) NOT NULL,
    origin character varying(32),
    content text NOT NULL,
    metadata_json json,
    created_at timestamp without time zone
);


--
-- Name: plan_proposals; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.plan_proposals (
    id character varying(64) NOT NULL,
    project_id character varying(64),
    payload_json json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: project_modes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.project_modes (
    project_id character varying(64) NOT NULL,
    mode character varying(16) NOT NULL,
    updated_at timestamp without time zone
);


--
-- Name: proposals; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.proposals (
    id character varying(64) NOT NULL,
    conversation_id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    title character varying(255) NOT NULL,
    origin character varying(32),
    rationale text,
    payload_json json,
    status character varying(32),
    created_at timestamp without time zone
);


--
-- Name: tool_invocations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.tool_invocations (
    id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    turn_id character varying(64),
    name character varying(64) NOT NULL,
    operation_class character varying(4) NOT NULL,
    args_json json,
    authorization_json json,
    outcome character varying(16) NOT NULL,
    result_json json,
    latency_ms integer,
    created_at timestamp without time zone
);


--
-- Name: audit_events audit_events_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.audit_events
    ADD CONSTRAINT audit_events_pkey PRIMARY KEY (id);


--
-- Name: conversations conversations_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.conversations
    ADD CONSTRAINT conversations_pkey PRIMARY KEY (id);


--
-- Name: knowledge_embeddings knowledge_embeddings_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.knowledge_embeddings
    ADD CONSTRAINT knowledge_embeddings_pkey PRIMARY KEY (chunk_id);


--
-- Name: message_embeddings message_embeddings_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.message_embeddings
    ADD CONSTRAINT message_embeddings_pkey PRIMARY KEY (message_id);


--
-- Name: messages messages_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.messages
    ADD CONSTRAINT messages_pkey PRIMARY KEY (id);


--
-- Name: plan_proposals plan_proposals_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.plan_proposals
    ADD CONSTRAINT plan_proposals_pkey PRIMARY KEY (id);


--
-- Name: project_modes project_modes_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_modes
    ADD CONSTRAINT project_modes_pkey PRIMARY KEY (project_id);


--
-- Name: proposals proposals_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.proposals
    ADD CONSTRAINT proposals_pkey PRIMARY KEY (id);


--
-- Name: tool_invocations tool_invocations_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tool_invocations
    ADD CONSTRAINT tool_invocations_pkey PRIMARY KEY (id);


--
-- Name: ix_audit_events_action; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_audit_events_action ON public.audit_events USING btree (action);


--
-- Name: ix_audit_events_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_audit_events_project_id ON public.audit_events USING btree (project_id);


--
-- Name: ix_audit_events_request_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_audit_events_request_id ON public.audit_events USING btree (request_id);


--
-- Name: ix_audit_events_ts; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_audit_events_ts ON public.audit_events USING btree (ts);


--
-- Name: ix_conversations_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_conversations_id ON public.conversations USING btree (id);


--
-- Name: ix_conversations_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_conversations_project_id ON public.conversations USING btree (project_id);


--
-- Name: ix_conversations_user_email; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_conversations_user_email ON public.conversations USING btree (user_email);


--
-- Name: ix_knowledge_embeddings_category; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_knowledge_embeddings_category ON public.knowledge_embeddings USING btree (category);


--
-- Name: ix_knowledge_embeddings_name; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_knowledge_embeddings_name ON public.knowledge_embeddings USING btree (name);


--
-- Name: ix_knowledge_embeddings_source_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_knowledge_embeddings_source_id ON public.knowledge_embeddings USING btree (source_id);


--
-- Name: ix_knowledge_embeddings_source_table; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_knowledge_embeddings_source_table ON public.knowledge_embeddings USING btree (source_table);


--
-- Name: ix_message_embeddings_conversation_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_message_embeddings_conversation_id ON public.message_embeddings USING btree (conversation_id);


--
-- Name: ix_message_embeddings_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_message_embeddings_project_id ON public.message_embeddings USING btree (project_id);


--
-- Name: ix_message_embeddings_user_email; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_message_embeddings_user_email ON public.message_embeddings USING btree (user_email);


--
-- Name: ix_messages_conversation_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_messages_conversation_id ON public.messages USING btree (conversation_id);


--
-- Name: ix_messages_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_messages_id ON public.messages USING btree (id);


--
-- Name: ix_plan_proposals_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_plan_proposals_id ON public.plan_proposals USING btree (id);


--
-- Name: ix_plan_proposals_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_plan_proposals_project_id ON public.plan_proposals USING btree (project_id);


--
-- Name: ix_proposals_conversation_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_proposals_conversation_id ON public.proposals USING btree (conversation_id);


--
-- Name: ix_proposals_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_proposals_id ON public.proposals USING btree (id);


--
-- Name: ix_proposals_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_proposals_project_id ON public.proposals USING btree (project_id);


--
-- Name: ix_tool_invocations_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_tool_invocations_id ON public.tool_invocations USING btree (id);


--
-- Name: ix_tool_invocations_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_tool_invocations_project_id ON public.tool_invocations USING btree (project_id);


--
-- Name: ix_tool_invocations_turn_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_tool_invocations_turn_id ON public.tool_invocations USING btree (turn_id);


--
-- Name: messages messages_conversation_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.messages
    ADD CONSTRAINT messages_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES public.conversations(id);


--
-- Name: proposals proposals_conversation_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.proposals
    ADD CONSTRAINT proposals_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES public.conversations(id);


--
-- PostgreSQL database dump complete
--

\unrestrict dL9a8aYo7nanxuHEouH4nSOYFJdDv8KoNrzAb57xgD8JZ8hHRcoJr3as7PewAGg

