--
-- PostgreSQL database dump
--

\restrict DRkcYAPyMsWVXxk6u9hi2li5ttuPgLhQNLf1Ev19OtWwSqeMXWdAK6oSSvfnh9X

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
-- Name: admin_declarations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.admin_declarations (
    kind character varying(32) NOT NULL,
    id character varying(64) NOT NULL,
    data json NOT NULL,
    created_at timestamp without time zone NOT NULL,
    updated_at timestamp without time zone NOT NULL
);


--
-- Name: admin_declarations admin_declarations_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.admin_declarations
    ADD CONSTRAINT admin_declarations_pkey PRIMARY KEY (kind, id);


--
-- PostgreSQL database dump complete
--

\unrestrict DRkcYAPyMsWVXxk6u9hi2li5ttuPgLhQNLf1Ev19OtWwSqeMXWdAK6oSSvfnh9X

