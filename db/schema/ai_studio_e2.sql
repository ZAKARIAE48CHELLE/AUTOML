--
-- PostgreSQL database dump
--

\restrict jHG1XpHJ0KxXqWybPdfRMNJUbnRxBJxiVDaY1fh5PRiQuZaxiVbl0CgQcDnLuLZ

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
-- Name: experiment_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.experiment_runs (
    id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    name character varying(255) NOT NULL,
    model_id character varying(64) NOT NULL,
    config_hash character varying(128) NOT NULL,
    protocol_hash character varying(128) NOT NULL,
    split_id character varying(64) NOT NULL,
    preprocess_spec_id character varying(64) NOT NULL,
    primary_metric character varying(64) NOT NULL,
    params json NOT NULL,
    metrics json NOT NULL,
    metrics_std json,
    test_metrics json,
    test_evaluated boolean NOT NULL,
    artifacts json NOT NULL,
    curve json,
    mlflow_run_id character varying(64),
    execution_id character varying(64),
    workflow_version_id character varying(64),
    duration_s double precision NOT NULL,
    seed integer NOT NULL,
    created_at character varying(64) NOT NULL
);


--
-- Name: idempotency_keys; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.idempotency_keys (
    key character varying(200) NOT NULL,
    kind character varying(32) NOT NULL,
    response json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: model_catalog; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.model_catalog (
    id character varying(64) NOT NULL,
    family character varying(64) NOT NULL,
    name character varying(255) NOT NULL,
    description text,
    default_params json,
    created_at timestamp without time zone
);


--
-- Name: model_registry; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.model_registry (
    id character varying(64) NOT NULL,
    name character varying(255) NOT NULL,
    version integer NOT NULL,
    run_id character varying(64) NOT NULL,
    project_id character varying(64),
    alias character varying(32),
    artifact_ref character varying(255) NOT NULL,
    input_schema json,
    environment json,
    checksum character varying(128),
    test_evaluated boolean NOT NULL,
    workflow_version_id character varying(64),
    created_at character varying(64) NOT NULL
);


--
-- Name: study_trials; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.study_trials (
    id character varying(64) NOT NULL,
    study_id character varying(64) NOT NULL,
    n integer NOT NULL,
    value double precision NOT NULL,
    params json,
    state character varying(32) NOT NULL
);


--
-- Name: training_jobs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.training_jobs (
    id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    model_id character varying(64) NOT NULL,
    status character varying(32) NOT NULL,
    progress double precision NOT NULL,
    metrics json,
    logs_ref character varying(255),
    run_id character varying(64),
    study_id character varying(64),
    error_code character varying(64),
    message text,
    created_at character varying(64) NOT NULL,
    completed_at timestamp without time zone
);


--
-- Name: tuning_studies; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.tuning_studies (
    id character varying(64) NOT NULL,
    job_id character varying(64) NOT NULL,
    status character varying(32) NOT NULL,
    run_id character varying(64),
    created_at timestamp without time zone
);


--
-- Name: experiment_runs experiment_runs_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.experiment_runs
    ADD CONSTRAINT experiment_runs_pkey PRIMARY KEY (id);


--
-- Name: idempotency_keys idempotency_keys_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.idempotency_keys
    ADD CONSTRAINT idempotency_keys_pkey PRIMARY KEY (key);


--
-- Name: model_catalog model_catalog_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_catalog
    ADD CONSTRAINT model_catalog_pkey PRIMARY KEY (id);


--
-- Name: model_registry model_registry_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_registry
    ADD CONSTRAINT model_registry_pkey PRIMARY KEY (id);


--
-- Name: study_trials study_trials_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.study_trials
    ADD CONSTRAINT study_trials_pkey PRIMARY KEY (id);


--
-- Name: training_jobs training_jobs_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.training_jobs
    ADD CONSTRAINT training_jobs_pkey PRIMARY KEY (id);


--
-- Name: tuning_studies tuning_studies_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tuning_studies
    ADD CONSTRAINT tuning_studies_pkey PRIMARY KEY (id);


--
-- Name: ix_experiment_runs_execution_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_experiment_runs_execution_id ON public.experiment_runs USING btree (execution_id);


--
-- Name: ix_experiment_runs_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_experiment_runs_id ON public.experiment_runs USING btree (id);


--
-- Name: ix_experiment_runs_model_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_experiment_runs_model_id ON public.experiment_runs USING btree (model_id);


--
-- Name: ix_experiment_runs_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_experiment_runs_project_id ON public.experiment_runs USING btree (project_id);


--
-- Name: ix_experiment_runs_protocol_hash; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_experiment_runs_protocol_hash ON public.experiment_runs USING btree (protocol_hash);


--
-- Name: ix_experiment_runs_workflow_version_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_experiment_runs_workflow_version_id ON public.experiment_runs USING btree (workflow_version_id);


--
-- Name: ix_model_catalog_family; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_model_catalog_family ON public.model_catalog USING btree (family);


--
-- Name: ix_model_catalog_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_model_catalog_id ON public.model_catalog USING btree (id);


--
-- Name: ix_model_registry_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_model_registry_id ON public.model_registry USING btree (id);


--
-- Name: ix_model_registry_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_model_registry_project_id ON public.model_registry USING btree (project_id);


--
-- Name: ix_model_registry_run_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_model_registry_run_id ON public.model_registry USING btree (run_id);


--
-- Name: ix_model_registry_workflow_version_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_model_registry_workflow_version_id ON public.model_registry USING btree (workflow_version_id);


--
-- Name: ix_study_trials_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_study_trials_id ON public.study_trials USING btree (id);


--
-- Name: ix_study_trials_study_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_study_trials_study_id ON public.study_trials USING btree (study_id);


--
-- Name: ix_training_jobs_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_training_jobs_id ON public.training_jobs USING btree (id);


--
-- Name: ix_training_jobs_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_training_jobs_project_id ON public.training_jobs USING btree (project_id);


--
-- Name: ix_tuning_studies_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_tuning_studies_id ON public.tuning_studies USING btree (id);


--
-- Name: ix_tuning_studies_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_tuning_studies_job_id ON public.tuning_studies USING btree (job_id);


--
-- PostgreSQL database dump complete
--

\unrestrict jHG1XpHJ0KxXqWybPdfRMNJUbnRxBJxiVDaY1fh5PRiQuZaxiVbl0CgQcDnLuLZ

