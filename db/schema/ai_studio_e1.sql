--
-- PostgreSQL database dump
--

\restrict 4bi4dSg7dhSphx6ugjPxeqjFMjdp78Ikyq4quzskNeEFE6lJkahzbPpeyCG6Pd2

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
-- Name: algorithms; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.algorithms (
    id integer NOT NULL,
    name text NOT NULL,
    category text NOT NULL,
    description text NOT NULL,
    formula text NOT NULL,
    assumptions text DEFAULT ''::text NOT NULL,
    limitations text DEFAULT ''::text NOT NULL,
    implementation_status text NOT NULL,
    python_module text,
    python_function text,
    reference_source_file text,
    reference_document_id integer,
    search_vector tsvector GENERATED ALWAYS AS (to_tsvector('french'::regconfig, ((((((((((COALESCE(name, ''::text) || ' '::text) || COALESCE(category, ''::text)) || ' '::text) || COALESCE(description, ''::text)) || ' '::text) || COALESCE(formula, ''::text)) || ' '::text) || COALESCE(assumptions, ''::text)) || ' '::text) || COALESCE(limitations, ''::text)))) STORED,
    CONSTRAINT algorithms_implementation_status_check CHECK ((implementation_status = ANY (ARRAY['IMPLEMENTED'::text, 'THEORETICAL_REFERENCE'::text, 'EXTENSION'::text])))
);


--
-- Name: algorithms_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.algorithms_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: algorithms_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.algorithms_id_seq OWNED BY public.algorithms.id;


--
-- Name: dataset_versions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.dataset_versions (
    id character varying(64) NOT NULL,
    dataset_id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    name character varying(255) NOT NULL,
    version integer,
    checksum character varying(128) NOT NULL,
    schema_json json,
    num_rows integer,
    num_columns integer,
    status character varying(32),
    uri character varying(512),
    created_at timestamp without time zone,
    preview_rows json
);


--
-- Name: datasets; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.datasets (
    id character varying(64) NOT NULL,
    project_id character varying(64) NOT NULL,
    name character varying(255) NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: documents; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.documents (
    id integer NOT NULL,
    title text NOT NULL,
    category text NOT NULL,
    source_file text NOT NULL,
    content text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: documents_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.documents_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: documents_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.documents_id_seq OWNED BY public.documents.id;


--
-- Name: preprocess_specs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.preprocess_specs (
    id character varying(64) NOT NULL,
    dataset_version_id character varying(64) NOT NULL,
    version integer NOT NULL,
    steps json NOT NULL,
    content_hash character varying(128) NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: projects; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.projects (
    id character varying(64) NOT NULL,
    name character varying(255) NOT NULL,
    role character varying(64),
    description text,
    created_at timestamp without time zone
);


--
-- Name: splits; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.splits (
    id character varying(64) NOT NULL,
    dataset_version_id character varying(64) NOT NULL,
    split_spec json NOT NULL,
    checksum character varying(128) NOT NULL,
    counts json NOT NULL,
    target_distribution json NOT NULL,
    created_at timestamp without time zone
);


--
-- Name: test_cases; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.test_cases (
    id integer NOT NULL,
    algorithm_id integer NOT NULL,
    test_name text NOT NULL,
    test_category text NOT NULL,
    input_data jsonb NOT NULL,
    expected_result jsonb NOT NULL,
    tolerance_absolute double precision DEFAULT 0.000000001 NOT NULL,
    tolerance_relative double precision DEFAULT 0.000001 NOT NULL,
    reference_source text DEFAULT ''::text NOT NULL,
    difficulty text DEFAULT 'normal'::text NOT NULL,
    enabled boolean DEFAULT true NOT NULL
);


--
-- Name: test_cases_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.test_cases_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: test_cases_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.test_cases_id_seq OWNED BY public.test_cases.id;


--
-- Name: users; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.users (
    id character varying(64) NOT NULL,
    email character varying(255) NOT NULL,
    name character varying(255) NOT NULL,
    role character varying(64),
    created_at timestamp without time zone,
    password_hash character varying(255)
);


--
-- Name: algorithms id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.algorithms ALTER COLUMN id SET DEFAULT nextval('public.algorithms_id_seq'::regclass);


--
-- Name: documents id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.documents ALTER COLUMN id SET DEFAULT nextval('public.documents_id_seq'::regclass);


--
-- Name: test_cases id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.test_cases ALTER COLUMN id SET DEFAULT nextval('public.test_cases_id_seq'::regclass);


--
-- Name: algorithms algorithms_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.algorithms
    ADD CONSTRAINT algorithms_name_key UNIQUE (name);


--
-- Name: algorithms algorithms_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.algorithms
    ADD CONSTRAINT algorithms_pkey PRIMARY KEY (id);


--
-- Name: dataset_versions dataset_versions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_versions
    ADD CONSTRAINT dataset_versions_pkey PRIMARY KEY (id);


--
-- Name: datasets datasets_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.datasets
    ADD CONSTRAINT datasets_pkey PRIMARY KEY (id);


--
-- Name: documents documents_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.documents
    ADD CONSTRAINT documents_pkey PRIMARY KEY (id);


--
-- Name: documents documents_source_file_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.documents
    ADD CONSTRAINT documents_source_file_key UNIQUE (source_file);


--
-- Name: preprocess_specs preprocess_specs_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.preprocess_specs
    ADD CONSTRAINT preprocess_specs_pkey PRIMARY KEY (id);


--
-- Name: projects projects_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projects
    ADD CONSTRAINT projects_pkey PRIMARY KEY (id);


--
-- Name: splits splits_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.splits
    ADD CONSTRAINT splits_pkey PRIMARY KEY (id);


--
-- Name: test_cases test_cases_algorithm_id_test_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.test_cases
    ADD CONSTRAINT test_cases_algorithm_id_test_name_key UNIQUE (algorithm_id, test_name);


--
-- Name: test_cases test_cases_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.test_cases
    ADD CONSTRAINT test_cases_pkey PRIMARY KEY (id);


--
-- Name: users users_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.users
    ADD CONSTRAINT users_pkey PRIMARY KEY (id);


--
-- Name: idx_algorithms_category; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_algorithms_category ON public.algorithms USING btree (category);


--
-- Name: idx_algorithms_search_gin; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_algorithms_search_gin ON public.algorithms USING gin (search_vector);


--
-- Name: idx_algorithms_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_algorithms_status ON public.algorithms USING btree (implementation_status);


--
-- Name: idx_test_cases_algo_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_test_cases_algo_id ON public.test_cases USING btree (algorithm_id);


--
-- Name: ix_dataset_versions_dataset_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_versions_dataset_id ON public.dataset_versions USING btree (dataset_id);


--
-- Name: ix_dataset_versions_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_versions_id ON public.dataset_versions USING btree (id);


--
-- Name: ix_datasets_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_datasets_id ON public.datasets USING btree (id);


--
-- Name: ix_datasets_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_datasets_project_id ON public.datasets USING btree (project_id);


--
-- Name: ix_preprocess_specs_content_hash; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_preprocess_specs_content_hash ON public.preprocess_specs USING btree (content_hash);


--
-- Name: ix_preprocess_specs_dataset_version_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_preprocess_specs_dataset_version_id ON public.preprocess_specs USING btree (dataset_version_id);


--
-- Name: ix_preprocess_specs_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_preprocess_specs_id ON public.preprocess_specs USING btree (id);


--
-- Name: ix_projects_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_projects_id ON public.projects USING btree (id);


--
-- Name: ix_splits_dataset_version_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_splits_dataset_version_id ON public.splits USING btree (dataset_version_id);


--
-- Name: ix_splits_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_splits_id ON public.splits USING btree (id);


--
-- Name: ix_users_email; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX ix_users_email ON public.users USING btree (email);


--
-- Name: ix_users_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_users_id ON public.users USING btree (id);


--
-- Name: algorithms algorithms_reference_document_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.algorithms
    ADD CONSTRAINT algorithms_reference_document_id_fkey FOREIGN KEY (reference_document_id) REFERENCES public.documents(id) ON DELETE SET NULL;


--
-- Name: dataset_versions dataset_versions_dataset_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_versions
    ADD CONSTRAINT dataset_versions_dataset_id_fkey FOREIGN KEY (dataset_id) REFERENCES public.datasets(id);


--
-- Name: datasets datasets_project_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.datasets
    ADD CONSTRAINT datasets_project_id_fkey FOREIGN KEY (project_id) REFERENCES public.projects(id);


--
-- Name: preprocess_specs preprocess_specs_dataset_version_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.preprocess_specs
    ADD CONSTRAINT preprocess_specs_dataset_version_id_fkey FOREIGN KEY (dataset_version_id) REFERENCES public.dataset_versions(id);


--
-- Name: splits splits_dataset_version_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.splits
    ADD CONSTRAINT splits_dataset_version_id_fkey FOREIGN KEY (dataset_version_id) REFERENCES public.dataset_versions(id);


--
-- Name: test_cases test_cases_algorithm_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.test_cases
    ADD CONSTRAINT test_cases_algorithm_id_fkey FOREIGN KEY (algorithm_id) REFERENCES public.algorithms(id) ON DELETE CASCADE;


--
-- PostgreSQL database dump complete
--

\unrestrict 4bi4dSg7dhSphx6ugjPxeqjFMjdp78Ikyq4quzskNeEFE6lJkahzbPpeyCG6Pd2

